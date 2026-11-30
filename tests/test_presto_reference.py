"""
Regression tests against PRESTO's golden FFTFIT dataset.

The dataset (tests/data/fftfit_reference.npz) was produced by PRESTO's original
Fortran FFTFIT, which this package wraps unmodified, so every case is expected
to reproduce: the same shifts, the same ngood, and the same failures. Adapted
from test_cprof.py and test_fftfit_port.py in PRESTO v6.4.0 (GPL v2).
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pytest

import fftfit._kernels as kernels
from fftfit import fftfit

REF = Path(__file__).parent / "data" / "fftfit_reference.npz"
TWOPI = 2.0 * np.pi

# Tolerances, as in PRESTO. The Fortran is single precision and only converges
# tau to ~edtau, so shifts are compared relative to the reported uncertainty.
SHIFT_SIGMA_FRAC = 0.25  # |shift - shift_ref| < this * eshift_ref ...
SHIFT_ABS_FLOOR = 0.05  # ... or within this many bins.
REL_TOL = 5e-3  # Relative tolerance for eshift, snr and b.
AMP_RTOL = 1e-4  # cprof amplitudes.
PHA_ATOL = 1e-3  # cprof phases (radians), on significant harmonics only.
PHA_AMP_FRAC = 1e-3  # "Significant" means amp > this * max(amp).


@pytest.fixture(scope="module")
def ref():
    # The `meta` array was pickled with NumPy 2, which refers to numpy._core.
    # NumPy < 2 calls it numpy.core, so alias it to be able to unpickle it.
    if not hasattr(np, "_core") and "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = np.core
        sys.modules["numpy._core.multiarray"] = np.core.multiarray
    with np.load(REF, allow_pickle=True) as d:
        arrays = {key: d[key] for key in d.files}
    return arrays["meta"], arrays


def test_dataset_contents(ref):
    meta, _ = ref
    assert len(meta) == 1320
    nbail = sum(r["eshift"] >= 999.0 for r in meta)
    assert nbail == 210
    assert all(r["shape"] == "sine" for r in meta if r["eshift"] >= 999.0)


def test_cprof_matches_reference(ref):
    meta, d = ref
    failures = []
    for r in meta:
        i = r["idx"]
        amp_ref, pha_ref = d[f"amp_{i}"], d[f"pha_{i}"]
        _, amp, pha = kernels.cprof(d[f"templ_{i}"])
        # The stored phases are rotated as in PRESTO's get_TOAs.py.
        pha = np.fmod(pha - np.arange(1, len(pha) + 1) * pha[0], TWOPI)

        peak = amp_ref.max()
        amp_ok = np.allclose(amp, amp_ref, rtol=AMP_RTOL, atol=AMP_RTOL * peak)
        sig = amp_ref > PHA_AMP_FRAC * peak
        dpha = np.angle(np.exp(1j * (pha - pha_ref)))
        pha_ok = np.all(np.abs(dpha[sig]) < PHA_ATOL)
        if not (amp_ok and pha_ok):
            failures.append((i, r.get("shape", r["tag"]), r["nbins"]))
    assert not failures, f"cprof mismatch in {len(failures)} cases: {failures[:5]}"


def compare(r, out):
    """Return a list of mismatches between one result and its reference row."""
    shift, eshift, snr, esnr, b, errb, ngood = out
    problems = []
    if ngood != r["ngood"]:
        problems.append(("ngood", ngood, r["ngood"]))

    ref_bail, bail = r["eshift"] >= 999.0, eshift >= 999.0
    if ref_bail or bail:
        if ref_bail != bail:
            problems.append(("bailout", bail, ref_bail))
        return problems

    dshift = abs(shift - r["shift"])
    if dshift > max(SHIFT_SIGMA_FRAC * r["eshift"], SHIFT_ABS_FLOOR):
        problems.append(("shift", shift, r["shift"]))
    for name, val, refval in [
        ("eshift", eshift, r["eshift"]),
        ("snr", snr, r["snr"]),
        ("b", b, r["b"]),
    ]:
        if abs(refval) > 1e-30 and abs(val - refval) > REL_TOL * abs(refval):
            problems.append((name, val, refval))
    return problems


def test_kernels_match_reference(ref):
    """The raw Fortran, fed exactly the inputs PRESTO's Fortran was given."""
    meta, d = ref
    failures = []
    for r in meta:
        i = r["idx"]
        out = kernels.fftfit(d[f"prof_{i}"], d[f"amp_{i}"], d[f"pha_{i}"])
        problems = compare(r, out)
        if problems:
            failures.append((i, r.get("shape", r["tag"]), problems))
    assert not failures, f"{len(failures)} mismatches: {failures[:5]}"


def test_fftfit_matches_reference(ref):
    """The public API, from template + profile, as PRESTO's measure_phase."""
    meta, d = ref
    failures = []
    for r in meta:
        i = r["idx"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = fftfit(d[f"prof_{i}"], d[f"templ_{i}"])
        problems = compare(r, res)
        if r["eshift"] >= 999.0:
            # PRESTO's failure tuple, with a warning.
            if tuple(res)[:6] != (0.0, 999.0, 0.0, 0.0, 0.0, 0.0):
                problems.append(("failure tuple", tuple(res)))
            if not any(issubclass(w.category, RuntimeWarning) for w in caught):
                problems.append(("no warning",))
        elif caught:
            problems.append(("unexpected warning", str(caught[0].message)))
        if problems:
            failures.append((i, r.get("shape", r["tag"]), problems))
    assert not failures, f"{len(failures)} mismatches: {failures[:5]}"
