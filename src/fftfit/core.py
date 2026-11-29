from typing import NamedTuple
import warnings

import numpy as np

import fftfit._kernels as kernels

# Limits of the original Fortran FFTFIT, which is kept unmodified:
#   * ffft.f is a radix-2 FFT, so the length must be a power of 2;
#   * fccf.f uses the first 16 harmonics, so at least 2 * 16 bins are needed;
#   * the work arrays have a fixed size of MAXSAM = 8192 samples.
MIN_NBINS = 32
MAX_NBINS = 8192


class FFTFitResult(NamedTuple):
    """
    Result of an FFTFIT run. Unpacks like the plain 7-tuple returned by the
    PRESTO/TEMPO ``fftfit`` routine.

    Attributes
    ----------
    shift : float
        Shift (in bins) that aligns the template with the profile.
    eshift : float
        One-sigma uncertainty in ``shift`` (in bins). A failed fit is flagged
        by ``shift == 0.0`` and ``eshift == 999.0``.
    snr : float
        Signal-to-noise ratio of the profile.
    esnr : float
        Uncertainty in ``snr``.
    b : float
        Scale factor relating the profile to the template.
    errb : float
        Uncertainty in ``b``.
    ngood : int
        Number of significant template harmonics used in the fit.
    """

    shift: float
    eshift: float
    snr: float
    esnr: float
    b: float
    errb: float
    ngood: int

    @property
    def failed(self) -> bool:
        """Whether the fit failed (the TEMPO/PRESTO ``eshift == 999`` flag)."""
        return self.shift == 0.0 and self.eshift >= 999.0


def _as_profile(x, name):
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def fftfit(prof, tmpl, rotate=True):
    """
    Measure the shift between a pulse profile and a template using the
    FFTFIT algorithm (J. H. Taylor, "Pulsar timing and relativistic gravity",
    Phil. Trans. R. Soc. Lond. A (1992), 341, 117-134), as implemented in
    TEMPO and PRESTO.

    The profile is modelled as ``prof(j) = a + b * tmpl(j - shift) + noise``
    and ``shift`` and ``b`` are found by chi-squared minimisation in the
    Fourier domain.

    Parameters
    ----------
    prof : array_like
        The observed pulse profile.
    tmpl : array_like
        The template (standard) profile. Must be the same length as ``prof``.
        The length must be a power of 2 between 32 and 8192 bins, which are
        the limits of the original Fortran code. Resample profiles of other
        lengths first, for example with ``scipy.signal.resample``.
    rotate : bool, optional
        If True (the default), the template harmonics are rotated so that the
        phase of the fundamental is zero, exactly as PRESTO's ``get_TOAs.py``
        does. ``shift`` is then measured relative to that phase zero-point
        rather than to bin 0 of ``tmpl``. Set this to False to get the shift
        of ``prof`` relative to ``tmpl`` as given.

    Returns
    -------
    FFTFitResult
        ``(shift, eshift, snr, esnr, b, errb, ngood)``, with ``shift`` and
        ``eshift`` in bins.

    Raises
    ------
    ValueError
        If the inputs are not 1-D, do not have the same length, contain
        non-finite values, or their length is not a power of 2 between 32
        and 8192.

    Warns
    -----
    RuntimeWarning
        If FFTFIT fails, in which case ``(0, 999, 0, 0, 0, 0, ngood)`` is
        returned, exactly as PRESTO does.

    Notes
    -----
    This wraps the original Fortran FFTFIT from TEMPO/PRESTO, unmodified,
    and so reproduces its known limitations. In particular, a template with
    fewer than 4 significant harmonics (``ngood < 4``), such as a pure
    sinusoid or a very broad pulse, always fails.
    """

    prof = _as_profile(prof, "prof")
    tmpl = _as_profile(tmpl, "tmpl")

    nbins = prof.size
    if tmpl.size != nbins:
        raise ValueError(
            f"prof and tmpl must have the same length, got {nbins} and {tmpl.size}."
        )
    if not (MIN_NBINS <= nbins <= MAX_NBINS) or nbins & (nbins - 1):
        raise ValueError(
            f"FFTFIT needs a profile length that is a power of 2 between "
            f"{MIN_NBINS} and {MAX_NBINS} bins, got {nbins}. Resample the "
            f"profile and template first, e.g. with "
            f"scipy.signal.resample(x, {_nearest_pow2(nbins)})."
        )

    _, amps, phz = kernels.cprof(tmpl)
    if rotate:
        ph0 = phz[0]
        phz = np.fmod(phz - np.arange(1, len(phz) + 1) * ph0, 2 * np.pi)

    shift, eshift, snr, esnr, b, errb, ngood = kernels.fftfit(prof, amps, phz)
    result = FFTFitResult(
        float(shift),
        float(eshift),
        float(snr),
        float(esnr),
        float(b),
        float(errb),
        int(ngood),
    )
    if result.failed:
        # The Fortran leaves b and errb unset when it bails out, so they can
        # hold leftovers such as -inf. Return the same tuple as PRESTO does.
        result = FFTFitResult(0.0, 999.0, 0.0, 0.0, 0.0, 0.0, int(ngood))
        warnings.warn(
            f"FFTFIT failed (ngood = {result.ngood}); returning shift = 0, "
            f"eshift = 999. Templates with fewer than 4 significant harmonics "
            f"always fail.",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


def _nearest_pow2(n):
    n = min(max(int(n), MIN_NBINS), MAX_NBINS)
    return 1 << (n - 1).bit_length()
