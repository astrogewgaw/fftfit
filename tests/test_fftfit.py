import numpy as np
import pytest

import fftfit
from fftfit import FFTFitResult


def gaussian(nbins, phase, width=0.03):
    """A wrapped Gaussian pulse centred at `phase` (in turns)."""
    x = np.arange(nbins) / nbins
    dx = (x - phase + 0.5) % 1.0 - 0.5
    return np.exp(-0.5 * (dx / width) ** 2)


def fourier_shift(x, shift):
    """Shift `x` by a (possibly fractional) number of bins, so y(j) = x(j - shift)."""
    n = len(x)
    k = np.arange(n // 2 + 1)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * k * shift / n), n)


def wrapped(d, n):
    """Wrap a difference in bins into [-n/2, n/2)."""
    return (d + n / 2) % n - n / 2


@pytest.mark.parametrize("nbins", [64, 256, 1024])
@pytest.mark.parametrize("shift", [0.0, 3.0, 17.25, -40.6])
def test_noiseless_shift(nbins, shift):
    tmpl = gaussian(nbins, 0.5)
    prof = 5.0 + 3.0 * fourier_shift(tmpl, shift)
    res = fftfit.fftfit(prof, tmpl, rotate=False)
    assert not res.failed
    assert abs(wrapped(res.shift - shift, nbins)) < 0.01
    assert res.b == pytest.approx(3.0, rel=1e-3)


def test_noisy_shift_within_errors():
    rng = np.random.default_rng(42)
    nbins = 512
    tmpl = gaussian(nbins, 0.3)
    pulls = []
    for shift in rng.uniform(-nbins / 2, nbins / 2, 200):
        prof = 10.0 * fourier_shift(tmpl, shift) + rng.standard_normal(nbins)
        res = fftfit.fftfit(prof, tmpl, rotate=False)
        assert not res.failed
        pulls.append(wrapped(res.shift - shift, nbins) / res.eshift)
    pulls = np.abs(pulls)
    assert np.mean(pulls < 3.0) > 0.97
    assert 0.4 < np.median(pulls) < 1.0


def test_poisson_integer_input():
    rng = np.random.default_rng(0)
    tmpl = 100.0 + 400.0 * gaussian(256, 0.5)
    prof = rng.poisson(np.roll(tmpl, 30))  # int64 counts
    res = fftfit.fftfit(prof, tmpl, rotate=False)
    assert abs(wrapped(res.shift - 30, 256)) < 3 * res.eshift


def test_issue_1_sinusoidal_template():
    """
    The template from gh-1. A sinusoid has fewer than 4 significant harmonics,
    which the original FFTFIT cannot fit. It must fail cleanly, as in PRESTO,
    instead of returning leftovers like b = -inf.
    """
    rng = np.random.default_rng(1)
    nbins = 1024
    tmpl = 100 * (1 + 0.2 * np.sin(2 * np.pi * np.arange(nbins) / nbins))
    prof = np.roll(rng.poisson(tmpl), 100)
    with pytest.warns(RuntimeWarning, match="fewer than 4"):
        res = fftfit.fftfit(prof, tmpl)
    assert res.failed
    assert res.ngood < 4
    assert tuple(res)[:6] == (0.0, 999.0, 0.0, 0.0, 0.0, 0.0)


def test_issue_1_non_power_of_2():
    """The 1000-bin profile from gh-1 used to give garbage silently."""
    x = 100 * (1 + 0.2 * np.sin(2 * np.pi * np.arange(1000) / 1000))
    with pytest.raises(ValueError, match="resample\\(x, 1024\\)"):
        fftfit.fftfit(x, x)


def test_rotate_offset_is_fundamental_phase():
    """rotate=True measures the shift from the template's fundamental phase."""
    nbins = 256
    tmpl = gaussian(nbins, 0.25) + 0.5 * gaussian(nbins, 0.6)
    prof = fourier_shift(tmpl, 12.0)
    plain = fftfit.fftfit(prof, tmpl, rotate=False)
    rot = fftfit.fftfit(prof, tmpl, rotate=True)
    ph0 = np.angle(np.conj(np.fft.rfft(tmpl)[1]))
    expected = plain.shift + ph0 * nbins / (2 * np.pi)
    assert abs(wrapped(rot.shift - expected, nbins)) < 0.01


def test_8192_bins():
    """8192 bins is the largest size the Fortran work arrays can hold."""
    nbins = 8192
    tmpl = gaussian(nbins, 0.5, width=0.01)
    prof = fourier_shift(tmpl, 1234.5)
    res = fftfit.fftfit(prof, tmpl, rotate=False)
    assert abs(res.shift - 1234.5) < 0.05


def test_result_unpacks_like_tuple():
    tmpl = gaussian(128, 0.5)
    res = fftfit.fftfit(np.roll(tmpl, 5), tmpl)
    assert isinstance(res, FFTFitResult)
    shift, eshift, snr, esnr, b, errb, ngood = res
    assert shift == res.shift and ngood == res.ngood
    assert isinstance(ngood, int)


def test_failure_warns_and_flags():
    # A flat template has no significant harmonics at all.
    tmpl = np.ones(128)
    prof = np.random.default_rng(3).standard_normal(128)
    with pytest.warns(RuntimeWarning):
        res = fftfit.fftfit(prof, tmpl)
    assert res.failed
    assert (res.shift, res.eshift, res.b, res.errb) == (0.0, 999.0, 0.0, 0.0)


@pytest.mark.parametrize("nbins", [1000, 100, 16, 16384])
def test_bad_length_raises(nbins):
    x = gaussian(nbins, 0.5)
    with pytest.raises(ValueError, match="power of 2"):
        fftfit.fftfit(x, x)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        fftfit.fftfit(gaussian(128, 0.5), gaussian(256, 0.5))


def test_non_1d_raises():
    with pytest.raises(ValueError, match="one-dimensional"):
        fftfit.fftfit(np.ones((2, 64)), np.ones((2, 64)))


def test_non_finite_raises():
    x = gaussian(64, 0.5)
    y = x.copy()
    y[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fftfit.fftfit(y, x)


def test_version():
    assert isinstance(fftfit.version, str) and fftfit.version
    assert fftfit.__version__ == fftfit.version
