import math
import os

import pytest

import genvarloader._threads as th


def _constrain_detected_cpus(monkeypatch, n: int) -> None:
    """Make CPU detection report exactly `n`, regardless of platform.

    `_resolve_num_threads` prefers `os.sched_getaffinity` (Linux, cgroup-aware)
    and falls back to `os.cpu_count` elsewhere. macOS has no `sched_getaffinity`,
    so patch it where it exists and otherwise patch the fallback.
    """
    try:
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(n)))
    except AttributeError:
        monkeypatch.setattr(os, "cpu_count", lambda: n)


def test_resolve_honors_env_override(monkeypatch):
    monkeypatch.setenv("GVL_NUM_THREADS", "7")
    assert th._resolve_num_threads() == 7


def test_resolve_env_not_clamped(monkeypatch):
    # New behavior: env is NOT clamped to any numba limit; user is responsible.
    monkeypatch.setenv("GVL_NUM_THREADS", "9999")
    assert th._resolve_num_threads() == 9999


def test_resolve_uses_cgroup_affinity(monkeypatch):
    monkeypatch.delenv("GVL_NUM_THREADS", raising=False)
    _constrain_detected_cpus(monkeypatch, 52)
    assert th._resolve_num_threads() == 52


def test_resolve_malformed_env_falls_back_to_affinity(monkeypatch):
    # a non-integer override must not break import; fall through to detection
    monkeypatch.setenv("GVL_NUM_THREADS", "auto")
    _constrain_detected_cpus(monkeypatch, 52)
    assert th._resolve_num_threads() == 52


def test_should_parallelize_threshold(monkeypatch):
    # Reset cached thread count so monkeypatch takes effect.
    monkeypatch.setattr(th, "_NUM_THREADS", None)
    monkeypatch.delenv("GVL_NUM_THREADS", raising=False)
    _constrain_detected_cpus(monkeypatch, 4)
    thresh = th._MIN_PARALLEL_BYTES
    assert th.should_parallelize(thresh - 1) is False
    assert th.should_parallelize(thresh) is True


@pytest.mark.parametrize("n_threads", [1, 4, 24, 32, 96])
def test_should_parallelize_is_thread_count_independent(monkeypatch, n_threads):
    """The size gate must not scale with the worker count.

    Regression for issue #349: the floor used to be
    ``num_threads() * _MIN_PARALLEL_BYTES``, so a 28 MB batch parallelised at
    24 threads and ran fully serial at 32 -- asking for more threads raised the
    bar for using any of them.
    """
    monkeypatch.setattr(th, "_NUM_THREADS", None)
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    monkeypatch.setenv("GVL_NUM_THREADS", str(n_threads))
    batch = 28 * (1 << 20)  # the reporter's production batch
    assert th.num_threads() == n_threads
    assert th.should_parallelize(batch) is True


@pytest.mark.parametrize("val", ["1", "true", "TRUE", "yes", "on", "On"])
def test_force_parallel_truthy(monkeypatch, val):
    """The deprecated env var is still honoured (issue #469), and warns."""
    monkeypatch.setattr(th, "_WARNED_FORCE_PARALLEL", False)
    monkeypatch.setenv("GVL_FORCE_PARALLEL", val)
    # Below the byte threshold, but forced on → parallel.
    with pytest.warns(DeprecationWarning, match=r"parallel=True"):
        assert th.should_parallelize(0) is True


def test_force_parallel_warns_once_per_process(monkeypatch, recwarn):
    monkeypatch.setattr(th, "_WARNED_FORCE_PARALLEL", False)
    monkeypatch.setenv("GVL_FORCE_PARALLEL", "1")
    for _ in range(3):
        assert th.should_parallelize(0) is True
    dep = [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1


@pytest.mark.parametrize("val", [None, "0", "false", ""])
def test_force_parallel_unset_or_falsy_does_not_warn(monkeypatch, recwarn, val):
    monkeypatch.setattr(th, "_WARNED_FORCE_PARALLEL", False)
    if val is None:
        monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    else:
        monkeypatch.setenv("GVL_FORCE_PARALLEL", val)
    th.should_parallelize(0)
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_explicit_parallel_policy_forces_parallel_without_env(monkeypatch, recwarn):
    """The supported way to force parallel: no env var, no warning."""
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    with th.parallel_policy(True):
        assert th.should_parallelize(0) is True
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize("val", ["0", "false", "no", "off", "", "banana"])
def test_force_parallel_falsy_falls_back_to_threshold(monkeypatch, val):
    monkeypatch.setattr(th, "_NUM_THREADS", None)
    monkeypatch.delenv("GVL_NUM_THREADS", raising=False)
    monkeypatch.setenv("GVL_FORCE_PARALLEL", val)
    _constrain_detected_cpus(monkeypatch, 4)
    # Not forced → normal size gate applies.
    assert th.should_parallelize(0) is False
    assert th.should_parallelize(th._MIN_PARALLEL_BYTES) is True


def test_force_parallel_unset(monkeypatch):
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    monkeypatch.setattr(th, "_NUM_THREADS", None)
    monkeypatch.delenv("GVL_NUM_THREADS", raising=False)
    _constrain_detected_cpus(monkeypatch, 4)
    assert th.should_parallelize(0) is False


def test_cgroup_quota_v2_parses_cpu_max(monkeypatch, tmp_path):
    f = tmp_path / "cpu.max"
    f.write_text("1530000 100000\n")  # 15.3 cores
    monkeypatch.setattr(th, "_CGROUP_V2_CPU_MAX", f)
    monkeypatch.setattr(th, "_CGROUP_V1_QUOTA", tmp_path / "nope_quota")
    monkeypatch.setattr(th, "_CGROUP_V1_PERIOD", tmp_path / "nope_period")
    assert th._cgroup_cpu_quota() == math.ceil(1530000 / 100000)  # 16


def test_cgroup_quota_v2_max_is_none(monkeypatch, tmp_path):
    f = tmp_path / "cpu.max"
    f.write_text("max 100000\n")  # unlimited
    monkeypatch.setattr(th, "_CGROUP_V2_CPU_MAX", f)
    monkeypatch.setattr(th, "_CGROUP_V1_QUOTA", tmp_path / "nope_quota")
    monkeypatch.setattr(th, "_CGROUP_V1_PERIOD", tmp_path / "nope_period")
    assert th._cgroup_cpu_quota() is None


def test_cgroup_quota_v1_fallback(monkeypatch, tmp_path):
    q = tmp_path / "cfs_quota_us"
    p = tmp_path / "cfs_period_us"
    q.write_text("800000\n")
    p.write_text("100000\n")
    monkeypatch.setattr(th, "_CGROUP_V2_CPU_MAX", tmp_path / "absent")
    monkeypatch.setattr(th, "_CGROUP_V1_QUOTA", q)
    monkeypatch.setattr(th, "_CGROUP_V1_PERIOD", p)
    assert th._cgroup_cpu_quota() == 8


def test_cgroup_quota_none_when_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(th, "_CGROUP_V2_CPU_MAX", tmp_path / "absent1")
    monkeypatch.setattr(th, "_CGROUP_V1_QUOTA", tmp_path / "absent2")
    monkeypatch.setattr(th, "_CGROUP_V1_PERIOD", tmp_path / "absent3")
    assert th._cgroup_cpu_quota() is None


def test_detect_cpus_takes_min_of_affinity_and_quota(monkeypatch, tmp_path):
    _constrain_detected_cpus(monkeypatch, 16)  # affinity reports 16
    monkeypatch.setattr(th, "_cgroup_cpu_quota", lambda: 15)
    assert th._detect_cpus() == 15


def test_detect_cpus_ignores_quota_when_none(monkeypatch):
    _constrain_detected_cpus(monkeypatch, 16)
    monkeypatch.setattr(th, "_cgroup_cpu_quota", lambda: None)
    assert th._detect_cpus() == 16


def test_cap_threads_overwrites_ambient_rayon(monkeypatch):
    # An ambient RAYON_NUM_THREADS (base image) must NOT win over GVL's count.
    monkeypatch.setenv("RAYON_NUM_THREADS", "16")
    monkeypatch.setattr(th, "_NUM_THREADS", None)
    monkeypatch.setenv("GVL_NUM_THREADS", "4")
    n = th.cap_threads()
    assert n == 4
    assert os.environ["RAYON_NUM_THREADS"] == "4"


def test_cap_threads_sets_when_unset(monkeypatch):
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(th, "_NUM_THREADS", None)
    monkeypatch.setenv("GVL_NUM_THREADS", "3")
    th.cap_threads()
    assert os.environ["RAYON_NUM_THREADS"] == "3"


# --- parallelism policy override (issue #352) -------------------------------
#
# Precedence is explicit > environment > size gate. The environment sets the
# *default*; an in-code setting overrides it. See #352 for why: a script that
# reads `parallel=False` must not run parallel because of a variable baked into
# a base image that the reader of the script cannot see. This is the same call
# #263 already made when `cap_threads` chose to overwrite an inherited
# RAYON_NUM_THREADS.


def test_parallel_default_is_auto(monkeypatch):
    """An untouched process behaves exactly as it did before #352."""
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    assert th._PARALLEL.get() == "auto"
    assert th.should_parallelize(0) is False
    assert th.should_parallelize(th._MIN_PARALLEL_BYTES) is True


@pytest.mark.parametrize(
    ("override", "env", "total_bytes", "expected"),
    [
        # explicit True wins over every environment and every size
        (True, None, 0, True),
        (True, "0", 0, True),
        (True, "1", 0, True),
        # explicit False wins over GVL_FORCE_PARALLEL -- the point of #352
        (False, None, 1 << 30, False),
        (False, "1", 1 << 30, False),
        (False, "1", 0, False),
        # "auto" defers to the environment...
        ("auto", "1", 0, True),
        # ...and then to the size gate
        ("auto", None, 0, False),
        ("auto", None, 1 << 30, True),
        ("auto", "0", 1 << 30, True),
        ("auto", "0", 0, False),
    ],
)
def test_parallel_precedence(monkeypatch, override, env, total_bytes, expected):
    if env is None:
        monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    else:
        monkeypatch.setenv("GVL_FORCE_PARALLEL", env)
    with th.parallel_policy(override):
        assert th.should_parallelize(total_bytes) is expected


def test_parallel_policy_restores_on_exit(monkeypatch):
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    with th.parallel_policy(False):
        assert th.should_parallelize(1 << 30) is False
    # must not leak into the next read
    assert th.should_parallelize(1 << 30) is True


def test_parallel_policy_restores_on_exception(monkeypatch):
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    with pytest.raises(RuntimeError):
        with th.parallel_policy(False):
            raise RuntimeError("boom")
    assert th.should_parallelize(1 << 30) is True


def test_parallel_policy_nests(monkeypatch):
    monkeypatch.delenv("GVL_FORCE_PARALLEL", raising=False)
    with th.parallel_policy(False):
        with th.parallel_policy(True):
            assert th.should_parallelize(0) is True
        assert th.should_parallelize(1 << 30) is False


def test_parallel_policy_rejects_garbage():
    """Invalid states unrepresentable at the boundary: fail fast, not silently."""
    with pytest.raises(ValueError, match="parallel"):
        with th.parallel_policy("sometimes"):  # pyrefly: ignore
            pass


def test_explicit_setting_skips_the_env_read(monkeypatch):
    """An explicit policy must not consult the environment at all.

    Not just an optimisation -- it is what makes the precedence real. If the
    env were still read, a truthy GVL_FORCE_PARALLEL would leak into a
    `parallel=False` read.
    """
    calls = []
    monkeypatch.setattr(th, "_force_parallel", lambda: calls.append(1) or True)
    with th.parallel_policy(False):
        assert th.should_parallelize(0) is False
    with th.parallel_policy(True):
        assert th.should_parallelize(0) is True
    assert calls == [], "explicit policy consulted the environment"
