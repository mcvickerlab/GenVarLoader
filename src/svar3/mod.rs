pub mod extend;
pub mod plan;
pub mod reconstruct;
pub mod store;
pub mod tracks;
pub mod variants;

// genoray's `ContigReader3` batch reads (`region_ilen_batch`,
// `query_batch_overlap`) always fan out over rayon's global pool, whatever the
// caller's `parallel` flag; the SVAR3 FFIs wrap them in this so a serial read
// never touches that pool (see `crate::pool`).
pub use crate::pool::with_parallelism;
