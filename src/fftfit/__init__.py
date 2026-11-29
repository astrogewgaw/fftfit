"""
The FFTFIT algorithm, in Python.
"""

from importlib.metadata import PackageNotFoundError, version as _pkg_version

from fftfit.core import FFTFitResult, fftfit

try:
    version = _pkg_version("fftfit")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    version = "0.0.0"

__version__ = version

__all__ = ["version", "__version__", "fftfit", "FFTFitResult"]
