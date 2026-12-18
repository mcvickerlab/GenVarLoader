use anyhow::{Context, Result};
use bigtools::{BigWigRead, Value};
use itertools::{izip, Itertools};
use ndarray::prelude::*;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};

const REGION_BATCH: usize = 512;

// If this alias is wrong for the pinned bigtools, the build error names the real type.
type BwReader = BigWigRead<bigtools::utils::reopen::ReopenableFile>;

thread_local! {
    static READERS: RefCell<HashMap<PathBuf, BwReader>> =
        RefCell::new(HashMap::new());
}

/// Decoded intervals for one cluster across all samples: per-sample Vec<Value>.
type RegionDecoded = Vec<Vec<Value>>;

/// Max span (bp) of a cluster of overlapping regions that share one query.
/// Larger clusters share more but hold more intervals in memory at once.
const CLUSTER_SPAN: i64 = 1 << 20;

/// Overlapping regions on one contig, queried once per sample.
struct Cluster {
    contig: String,
    start: i64,
    end: i64,
    /// Region indices, sorted by start.
    regions: Vec<usize>,
}

/// Group regions into clusters: regions (sorted by contig, start) join the
/// current cluster while they overlap it and the cluster span stays within
/// [`CLUSTER_SPAN`] (a single longer region is its own cluster).
fn cluster_regions(contigs: &[String], starts: &[i32], ends: &[i32]) -> Vec<Cluster> {
    let mut order: Vec<usize> = (0..starts.len()).collect();
    order.sort_by(|&a, &b| contigs[a].cmp(&contigs[b]).then(starts[a].cmp(&starts[b])));
    let mut clusters: Vec<Cluster> = Vec::new();
    for r in order {
        let (s, e) = (starts[r] as i64, ends[r] as i64);
        if let Some(c) = clusters.last_mut() {
            if c.contig == contigs[r] && s < c.end && e.max(c.end) - c.start <= CLUSTER_SPAN {
                c.end = c.end.max(e);
                c.regions.push(r);
                continue;
            }
        }
        clusters.push(Cluster {
            contig: contigs[r].clone(),
            start: s,
            end: e,
            regions: vec![r],
        });
    }
    clusters
}

/// Write a BigWig track as shared interval streams (dataset format 3).
///
/// Each cluster of overlapping regions is queried once per sample; the
/// coalesced intervals are appended to `starts/ends/values.npy` and every
/// `(region, sample)` row is a `[lo, hi)` slice of that stream, recorded in
/// `rows.npy` (i64 `(n_rows, 2)`, row = region * n_samples + sample).
/// `bounds.npy` (i32 `(n_regions, 2)`) holds each region's `[start, end)`;
/// readers clip a row's intervals to it, which reproduces exactly what a
/// per-region query would have returned.
pub fn write_track(
    paths: &[PathBuf],
    contigs: &[String],
    starts: ArrayView1<i32>,
    ends: ArrayView1<i32>,
    max_mem: usize,
    out_dir: &Path,
    _sample_less: bool,
) -> Result<()> {
    let n_regions = starts.len();
    let n_samples = paths.len();
    let starts = starts.as_slice().expect("starts contiguous");
    let ends = ends.as_slice().expect("ends contiguous");
    let clusters = cluster_regions(contigs, starts, ends);

    let mut starts_writer = BufWriter::new(File::create(out_dir.join("starts.npy"))?);
    let mut ends_writer = BufWriter::new(File::create(out_dir.join("ends.npy"))?);
    let mut values_writer = BufWriter::new(File::create(out_dir.join("values.npy"))?);
    let mut rows: Vec<[i64; 2]> = vec![[0, 0]; n_regions * n_samples];
    let mut acc: i64 = 0;

    for batch in clusters.chunks(REGION_BATCH) {
        // Parallel decode each cluster (all samples), preserving order via collect.
        let decoded: Vec<Result<RegionDecoded>> = batch
            .par_iter()
            .map(|c| {
                READERS.with(|cell| {
                    let mut readers = cell.borrow_mut();
                    let mut per_sample: RegionDecoded = Vec::with_capacity(n_samples);
                    for path in paths.iter() {
                        let bw = match readers.entry(path.clone()) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let reader = BigWigRead::open_file(path).with_context(|| {
                                    format!("Error opening bigWig {}", path.display())
                                })?;
                                e.insert(reader)
                            }
                        };
                        let contig = &c.contig;
                        let (max_len, name) = bw
                            .chroms()
                            .iter()
                            .filter_map(|ch| {
                                if &ch.name == contig || ch.name == format!("chr{contig}") {
                                    Some((ch.length, ch.name.clone()))
                                } else {
                                    None
                                }
                            })
                            .exactly_one()
                            .map_err(|_| {
                                anyhow::anyhow!(
                                    "Contig {:?} not found or multiple contigs match in {}",
                                    contig,
                                    path.display()
                                )
                            })?;
                        let q_start = c.start.max(0) as u32;
                        let q_end = c.end.clamp(0, max_len as i64) as u32;
                        let vals: Vec<Value> = if q_start < q_end {
                            bw.get_interval(name.as_str(), q_start, q_end)
                                .with_context(|| {
                                    format!(
                                        "Error reading intervals for contig {:?} in {}",
                                        contig,
                                        path.display()
                                    )
                                })?
                                .map(|v| v.with_context(|| "Error reading interval value"))
                                .collect::<Result<Vec<_>>>()?
                        } else {
                            Vec::new()
                        };
                        per_sample.push(coalesce_values(vals));
                    }
                    let cluster_bytes: usize =
                        per_sample.iter().map(|v| v.len()).sum::<usize>() * 12;
                    if cluster_bytes > max_mem {
                        anyhow::bail!(
                            "Memory usage per region exceeds max_mem ({} > {}).",
                            cluster_bytes,
                            max_mem
                        );
                    }
                    Ok(per_sample)
                })
            })
            .collect();

        for (c, per_sample) in batch.iter().zip(decoded) {
            for (s, sample_vals) in per_sample?.into_iter().enumerate() {
                let base = acc;
                for v in &sample_vals {
                    starts_writer.write_all(&(v.start as i32).to_le_bytes())?;
                    ends_writer.write_all(&(v.end as i32).to_le_bytes())?;
                    values_writer.write_all(&v.value.to_le_bytes())?;
                }
                acc += sample_vals.len() as i64;
                // Intervals are sorted and non-overlapping, so both ends are
                // monotone and binary-searchable.
                for &r in &c.regions {
                    let (r_start, r_end) = (starts[r].max(0) as u32, ends[r].max(0) as u32);
                    let lo = sample_vals.partition_point(|v| v.end <= r_start);
                    let hi = sample_vals.partition_point(|v| v.start < r_end).max(lo);
                    rows[r * n_samples + s] = [base + lo as i64, base + hi as i64];
                }
            }
        }
    }
    starts_writer.flush()?;
    ends_writer.flush()?;
    values_writer.flush()?;

    let mut rows_writer = BufWriter::new(File::create(out_dir.join("rows.npy"))?);
    for [lo, hi] in &rows {
        rows_writer.write_all(&lo.to_le_bytes())?;
        rows_writer.write_all(&hi.to_le_bytes())?;
    }
    rows_writer.flush()?;
    let mut bounds_writer = BufWriter::new(File::create(out_dir.join("bounds.npy"))?);
    for r in 0..n_regions {
        bounds_writer.write_all(&starts[r].to_le_bytes())?;
        bounds_writer.write_all(&ends[r].to_le_bytes())?;
    }
    bounds_writer.flush()?;
    Ok(())
}

/// Merge runs of touching intervals with bitwise-equal values (`[a, b) = v`
/// followed by `[b, c) = v` becomes `[a, c) = v`).
///
/// Painting the result writes exactly the bases and values the input does, so
/// every reader is unaffected; it only shrinks what is stored. BigWigs often
/// store one interval per base even where the signal is a long run.
pub fn coalesce_values(mut vals: Vec<Value>) -> Vec<Value> {
    vals.dedup_by(|cur, prev| {
        if cur.start == prev.end && cur.value.to_bits() == prev.value.to_bits() {
            prev.end = cur.end;
            true
        } else {
            false
        }
    });
    vals
}

pub fn count_intervals(
    paths: &Vec<PathBuf>,
    contig: &str,
    starts: ArrayView1<i32>,
    ends: ArrayView1<i32>,
) -> Result<Array2<i32>> {
    let n_samples = paths.len();
    let n_regions = starts.len();

    // layout is (samples, regions)
    let mut n_per_region_sample = Array2::<i32>::uninit((n_samples, n_regions));
    let n_per_region_sample_slice = n_per_region_sample.as_slice_mut().unwrap();

    paths
        .par_iter()
        .zip(n_per_region_sample_slice.par_chunks_exact_mut(n_regions))
        .for_each(|(path, n_slice)| {
            let mut bw = BigWigRead::open_file(path).expect("Error opening file");

            let (max_len, contig) = bw
                .chroms()
                .iter()
                .filter_map(|chrom| {
                    if chrom.name == contig || chrom.name == format!("chr{contig}") {
                        Some((chrom.length, chrom.name.clone()))
                    } else {
                        None
                    }
                })
                .exactly_one()
                .expect("Contig not found or multiple contigs match");

            starts
                .as_slice()
                .expect("Starts array is not contiguous")
                .iter()
                .zip(ends.as_slice().expect("Ends array is not contiguous"))
                .zip(n_slice.iter_mut())
                .for_each(|((&r_start, &r_end), n)| {
                    let r_start = r_start.max(0) as u32;
                    let r_end = (r_end as u32).min(max_len);

                    *n = MaybeUninit::new(
                        bw.get_interval(contig.as_str(), r_start, r_end)
                            .expect("Error starting interval reading")
                            .count() as i32,
                    );
                })
        });

    // convert layout to (regions, samples)
    unsafe {
        let n_per_region_sample = n_per_region_sample
            .assume_init()
            .t()
            .as_standard_layout()
            .to_owned();
        Ok(n_per_region_sample)
    }
}

/// # Safety
///
/// This is an UNSAFE function because it assumes the offsets exactly correspond to the intervals
/// in the bigwig files. If arbitrary offsets are used, this function can cause data races or
/// segfault by writing to unallocated memory. The only offsets that are valid are those from
/// [`count_intervals`] for the exact same arguments sans `offsets`.
pub unsafe fn intervals(
    paths: &Vec<PathBuf>,
    contig: &str,
    starts: ArrayView1<i32>,
    ends: ArrayView1<i32>,
    offsets: ArrayView1<i64>,
) -> Result<(Array2<u32>, Array1<f32>)> {
    let n_samples = paths.len();
    // flattened (regions, samples)
    let n_intervals = offsets[offsets.len() - 1] as usize;

    // layout is Ragged<(intervals, 2)> with shape (regions, samples)
    let coords = Array2::<u32>::uninit((n_intervals, 2));
    let values = Array1::<f32>::uninit(n_intervals);

    paths.par_iter().enumerate().for_each(|(s_idx, path)| {
        let mut bw = BigWigRead::open_file(path).expect("Error opening file");
        let (max_len, contig) = bw
            .chroms()
            .iter()
            .filter_map(|chrom| {
                if chrom.name == contig || chrom.name == format!("chr{contig}") {
                    Some((chrom.length, chrom.name.clone()))
                } else {
                    None
                }
            })
            .exactly_one()
            .expect("Contig not found or multiple contigs match");

        izip!(starts, ends)
            .enumerate()
            .for_each(|(r_idx, (&s, &e))| {
                let coords_ptr = coords.as_ptr() as *mut MaybeUninit<u32>;
                let values_ptr = values.as_ptr() as *mut MaybeUninit<f32>;
                let offset = offsets[r_idx * n_samples + s_idx] as usize;

                let r_start = s.max(0) as u32;
                let r_end = (e as u32).min(max_len);

                bw.get_interval(contig.as_str(), r_start, r_end)
                    .expect("Begin reading intervals")
                    .enumerate()
                    .for_each(|(i, itv)| {
                        let Value { start, end, value } = itv.expect("Read interval");
                        unsafe {
                            coords_ptr
                                .add((offset + i) * 2)
                                .write(MaybeUninit::new(start));
                            coords_ptr
                                .add((offset + i) * 2 + 1)
                                .write(MaybeUninit::new(end));
                            values_ptr.add(i + offset).write(MaybeUninit::new(value));
                        }
                    });
            })
    });

    unsafe {
        let coords = coords.assume_init();
        let values = values.assume_init();
        Ok((coords, values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use std::fs;

    fn fixture_paths() -> Vec<PathBuf> {
        // tests/data/bigwig/sample_{0,1}.bw (chr1 len 2000, chr2 len 1000)
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/bigwig");
        vec![base.join("sample_0.bw"), base.join("sample_1.bw")]
    }

    #[test]
    fn write_track_matches_count_and_intervals_oracle() {
        let paths = fixture_paths();
        let contigs = vec!["chr1".to_string(), "chr1".to_string()];
        let starts = array![0i32, 50];
        let ends = array![200i32, 110];
        let tmp = std::env::temp_dir().join("gvl_bw_write_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        write_track(
            &paths,
            &contigs,
            starts.view(),
            ends.view(),
            1 << 30,
            &tmp,
            false,
        )
        .unwrap();

        // Oracle: count_intervals (per contig) + intervals, replicating the Python path.
        // Region 0 and 1 are both on chr1; build expected offsets + packed bytes.
        let n0 = count_intervals(
            &paths,
            "chr1",
            array![0i32, 50].view(),
            array![200i32, 110].view(),
        )
        .unwrap(); // (regions, samples)
        let offsets: Vec<i64> = {
            let mut acc = 0i64;
            let mut v = vec![0i64];
            for r in 0..n0.nrows() {
                for s in 0..n0.ncols() {
                    acc += n0[[r, s]] as i64;
                    v.push(acc);
                }
            }
            v
        };
        let (coords, vals) = unsafe {
            intervals(
                &paths,
                "chr1",
                array![0i32, 50].view(),
                array![200i32, 110].view(),
                ndarray::aview1(&offsets),
            )
        }
        .unwrap();

        // Expand the shared streams: each row is a [lo, hi) slice clipped to
        // its region's bounds, which must equal the per-region oracle.
        let rd_i32 = |f: &str| -> Vec<i32> {
            fs::read(tmp.join(f))
                .unwrap()
                .chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let st = rd_i32("starts.npy");
        let en = rd_i32("ends.npy");
        let va: Vec<f32> = fs::read(tmp.join("values.npy"))
            .unwrap()
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let rows: Vec<i64> = fs::read(tmp.join("rows.npy"))
            .unwrap()
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let bounds = rd_i32("bounds.npy");
        assert_eq!(bounds, vec![0, 200, 50, 110]);
        let n_samples = paths.len();
        let mut got = Vec::new();
        let mut got_off = vec![0i64];
        for row in 0..rows.len() / 2 {
            let r = row / n_samples;
            let (bs, be) = (bounds[2 * r], bounds[2 * r + 1]);
            for k in rows[2 * row] as usize..rows[2 * row + 1] as usize {
                got.push((st[k].max(bs), en[k].min(be), va[k]));
            }
            got_off.push(got.len() as i64);
        }
        let exp: Vec<(i32, i32, f32)> = (0..vals.len())
            .map(|i| (coords[[i, 0]] as i32, coords[[i, 1]] as i32, vals[i]))
            .collect();
        assert_eq!(got_off, offsets, "row lengths mismatch");
        assert_eq!(got, exp, "intervals mismatch");
        // regions 0 and 1 overlap, so they share one stream per sample
        assert!(st.len() < got.len(), "overlapping regions were not shared");
    }

    #[test]
    fn write_track_errors_when_region_exceeds_max_mem() {
        let paths = fixture_paths();
        let contigs = vec!["chr1".to_string()];
        let starts = array![0i32];
        let ends = array![2000i32];
        let tmp = std::env::temp_dir().join("gvl_bw_write_oom");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        // max_mem = 1 byte -> any region with >=1 interval exceeds it
        let res = write_track(&paths, &contigs, starts.view(), ends.view(), 1, &tmp, false);
        assert!(res.is_err());
    }
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    fn v(start: u32, end: u32, value: f32) -> Value {
        Value { start, end, value }
    }

    #[test]
    fn merges_touching_equal_runs_only() {
        let got = coalesce_values(vec![
            v(0, 1, 1.0),
            v(1, 2, 1.0),
            v(2, 5, 1.0),
            v(5, 6, 2.0), // value change
            v(7, 8, 2.0), // gap
            v(8, 9, 2.0),
            v(9, 10, f32::NAN),
            v(10, 11, f32::NAN), // NaN runs merge (bitwise equal)
        ]);
        let got: Vec<(u32, u32, u32)> = got
            .iter()
            .map(|x| (x.start, x.end, x.value.to_bits()))
            .collect();
        assert_eq!(
            got,
            vec![
                (0, 5, 1.0f32.to_bits()),
                (5, 6, 2.0f32.to_bits()),
                (7, 9, 2.0f32.to_bits()),
                (9, 11, f32::NAN.to_bits()),
            ]
        );
    }

    #[test]
    fn empty_and_single() {
        assert!(coalesce_values(vec![]).is_empty());
        assert_eq!(coalesce_values(vec![v(3, 4, 0.5)]).len(), 1);
    }
}
