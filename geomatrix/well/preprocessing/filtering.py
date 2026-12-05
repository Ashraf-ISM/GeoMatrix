"""Smoothing and low-pass filtering of well-log curves.

Common behaviour
----------------
* Filters work **in sample space** and assume a *regularly sampled* depth axis
  (resample first otherwise; :func:`smooth_curves` enforces this by default).
* Missing samples are preserved and never bridged: each maximal run of valid
  samples is filtered **independently**, so values on one side of a gap cannot
  influence the other side and edge effects are confined to the run's ends.
  Samples that are not finite in the input keep their input value.
* Runs shorter than the filter needs are, by choice, left unchanged
  (``short_segments="keep"``) or set to ``NaN`` (``"nan"``).
* Boundaries use edge replication (``mode="nearest"``), except Savitzky-Golay,
  which fits a polynomial to the edge window (``mode="interp"``).
* The input is never modified.

.. warning::
   Smoothing changes real geological signal. It reduces vertical resolution,
   lowers the amplitude of thin beds and shifts the apparent position of sharp
   boundaries (to varying degrees depending on the method). Never smooth a curve
   and then interpret bed thickness, peak values or net pay from it without
   checking against the raw data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, signal

from geomatrix.exceptions import InvalidDepthError
from geomatrix.well import depth as _depth
from geomatrix.well.models import Well
from geomatrix.well.preprocessing._common import resolve_curves, store_curves

SmoothMethod = Literal["moving_average", "median", "gaussian", "savgol", "lowpass"]
ShortSegments = Literal["keep", "nan"]
SMOOTH_METHODS: tuple[str, ...] = (
    "moving_average",
    "median",
    "gaussian",
    "savgol",
    "lowpass",
)

_Kernel = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def _check_odd_window(window: int, name: str = "window", minimum: int = 1) -> None:
    if int(window) != window or window < minimum or window % 2 == 0:
        msg = f"{name} must be an odd integer >= {minimum}, got {window}."
        raise ValueError(msg)


def _filter_segments(
    values: ArrayLike,
    kernel: _Kernel,
    min_len: int,
    short_segments: ShortSegments,
) -> tuple[NDArray[np.float64], int]:
    """Apply *kernel* to every run of finite samples; return (result, n_short)."""
    if short_segments not in ("keep", "nan"):
        msg = "short_segments must be 'keep' or 'nan'."
        raise ValueError(msg)
    y = np.array(values, dtype=np.float64, copy=True)
    if y.ndim != 1:
        msg = "values must be one-dimensional."
        raise ValueError(msg)
    ok = np.isfinite(y)
    if not ok.any():
        return y, 0

    edges = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(np.int8)))
    n_short = 0
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        seg = y[start:stop]
        if seg.size < min_len:
            n_short += int(seg.size)
            if short_segments == "nan":
                y[start:stop] = np.nan
            continue
        y[start:stop] = kernel(seg.copy())
    return y, n_short


def _moving_average_kernel(window: int) -> _Kernel:
    def kernel(seg: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(ndimage.uniform_filter1d(seg, size=window, mode="nearest"))

    return kernel


def _median_kernel(window: int) -> _Kernel:
    def kernel(seg: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(ndimage.median_filter(seg, size=window, mode="nearest"))

    return kernel


def _gaussian_radius(sigma: float, truncate: float = 4.0) -> int:
    return int(truncate * sigma + 0.5)


def _gaussian_kernel(sigma: float) -> _Kernel:
    def kernel(seg: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            ndimage.gaussian_filter1d(seg, sigma=sigma, mode="nearest", truncate=4.0)
        )

    return kernel


def _savgol_kernel(window: int, polyorder: int) -> _Kernel:
    def kernel(seg: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            signal.savgol_filter(
                seg, window_length=window, polyorder=polyorder, mode="interp"
            )
        )

    return kernel


def moving_average(
    values: ArrayLike, window: int, *, short_segments: ShortSegments = "keep"
) -> NDArray[np.float64]:
    r"""Centred moving average (boxcar filter).

    .. math:: \bar{x}_i = \frac{1}{w}\sum_{j=-(w-1)/2}^{(w-1)/2} x_{i+j}

    Parameters
    ----------
    values : array_like
        Curve values on a regular depth grid; non-finite samples are preserved.
    window : int
        Odd window length ``w`` in samples.
    short_segments : {"keep", "nan"}, optional
        What to do with valid runs shorter than ``window``.

    Returns
    -------
    numpy.ndarray
        Smoothed copy.

    Notes
    -----
    *Assumptions:* regular sampling; local averaging is appropriate.
    *Geological implications:* a linear filter that attenuates everything
    thinner than about ``w`` samples and smears sharp boundaries over ``w``
    samples. Thin beds lose amplitude (a bed thinner than the window is reduced
    toward its surroundings), so thin high-GR or low-resistivity layers can
    disappear. The kernel has a sinc-shaped frequency response with side lobes,
    so it is not a clean low-pass filter. A constant or perfectly linear curve is
    reproduced exactly away from the run ends.

    Examples
    --------
    >>> moving_average([0.0, 0.0, 3.0, 0.0, 0.0], window=3).tolist()
    [0.0, 1.0, 1.0, 1.0, 0.0]
    """
    _check_odd_window(window)
    return _filter_segments(
        values, _moving_average_kernel(window), window, short_segments
    )[0]


def median_filter(
    values: ArrayLike, window: int, *, short_segments: ShortSegments = "keep"
) -> NDArray[np.float64]:
    """Centred running median.

    Parameters
    ----------
    values : array_like
        Curve values on a regular depth grid; non-finite samples are preserved.
    window : int
        Odd window length in samples.
    short_segments : {"keep", "nan"}, optional
        What to do with valid runs shorter than ``window``.

    Returns
    -------
    numpy.ndarray
        Filtered copy.

    Notes
    -----
    *Assumptions:* regular sampling; spikes are narrower than half the window.
    *Geological implications:* nonlinear. It removes isolated spikes and keeps
    sharp, monotonic boundaries in place (no blurring of a step), which is why it
    is the usual choice for despiking. But it also deletes any real feature
    narrower than half the window - thin beds, coal stringers, hard streaks - and
    can flatten narrow peaks completely. Monotonic sequences pass through
    unchanged.

    Examples
    --------
    >>> median_filter([1.0, 1.0, 9.0, 1.0, 1.0], window=3).tolist()
    [1.0, 1.0, 1.0, 1.0, 1.0]
    """
    _check_odd_window(window)
    return _filter_segments(values, _median_kernel(window), window, short_segments)[0]


def gaussian_smooth(
    values: ArrayLike, sigma: float, *, short_segments: ShortSegments = "keep"
) -> NDArray[np.float64]:
    r"""Gaussian smoothing with standard deviation ``sigma`` samples.

    Convolution with :math:`g_j \propto e^{-j^2/2\sigma^2}`, truncated at
    :math:`\pm 4\sigma` and normalised to unit sum.

    Parameters
    ----------
    values : array_like
        Curve values on a regular depth grid; non-finite samples are preserved.
    sigma : float
        Standard deviation in samples (> 0). The filter is effectively
        ``2 * int(4*sigma + 0.5) + 1`` samples wide.
    short_segments : {"keep", "nan"}, optional
        What to do with valid runs shorter than that width.

    Returns
    -------
    numpy.ndarray
        Smoothed copy.

    Notes
    -----
    *Assumptions:* regular sampling; the signal is smooth at scales above
    ``sigma``. *Geological implications:* a linear low-pass filter with no
    side lobes and no overshoot, so it never creates artificial oscillations -
    but it blurs boundaries symmetrically and lowers thin-bed peaks (a bed of
    thickness :math:`t \ll \sigma` is attenuated roughly in proportion to
    :math:`t/\sigma`). Preserves the mean and constants exactly.

    Examples
    --------
    >>> gaussian_smooth([5.0] * 12, sigma=1.5).round(12).tolist()[:3]
    [5.0, 5.0, 5.0]
    """
    if not sigma > 0:
        msg = f"sigma must be positive, got {sigma}."
        raise ValueError(msg)
    width = 2 * _gaussian_radius(sigma) + 1
    return _filter_segments(values, _gaussian_kernel(sigma), width, short_segments)[0]


def savgol_smooth(
    values: ArrayLike,
    window: int,
    polyorder: int = 2,
    *,
    short_segments: ShortSegments = "keep",
) -> NDArray[np.float64]:
    r"""Savitzky-Golay smoothing: local least-squares polynomial fit.

    For each sample, a polynomial of degree ``polyorder`` is fitted by least
    squares to the ``window`` surrounding samples and evaluated at the centre
    (Savitzky & Golay, 1964). At the ends of a valid run the polynomial fitted to
    the first/last window is used.

    Parameters
    ----------
    values : array_like
        Curve values on a regular depth grid; non-finite samples are preserved.
    window : int
        Odd window length in samples, ``window > polyorder``.
    polyorder : int, optional
        Polynomial degree (default 2).
    short_segments : {"keep", "nan"}, optional
        What to do with valid runs shorter than ``window``.

    Returns
    -------
    numpy.ndarray
        Smoothed copy.

    Notes
    -----
    *Assumptions:* regular sampling; the underlying signal is locally well
    approximated by a low-order polynomial. *Geological implications:* by
    construction it reproduces any polynomial of degree <= ``polyorder`` exactly
    (including at the run ends), so it preserves peak heights, widths and
    gradients far better than a moving average of the same width. The price is
    that its response has side lobes: near sharp steps it can overshoot and
    ring, producing small artificial highs/lows next to boundaries, and it
    amplifies noise less effectively than a Gaussian of equal width.

    Examples
    --------
    >>> x = [float(i) ** 2 for i in range(9)]
    >>> bool(np.allclose(savgol_smooth(x, window=5, polyorder=2), x))
    True
    """
    _check_odd_window(window, minimum=3)
    if polyorder < 0 or polyorder >= window:
        msg = f"polyorder must satisfy 0 <= polyorder < window, got {polyorder}."
        raise ValueError(msg)
    return _filter_segments(
        values, _savgol_kernel(window, polyorder), window, short_segments
    )[0]


def _lowpass_kernel(cutoff: float, step: float, order: int) -> tuple[_Kernel, int]:
    nyquist = 0.5 / step
    if not 0 < cutoff < nyquist:
        msg = (
            f"cutoff must lie between 0 and the Nyquist frequency {nyquist:g} "
            f"cycles per depth unit (step {step:g}); got {cutoff:g}."
        )
        raise ValueError(msg)
    sos = signal.butter(order, cutoff / nyquist, btype="low", output="sos")
    ntaps = 2 * sos.shape[0] + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    padlen = 3 * ntaps

    def kernel(seg: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(signal.sosfiltfilt(sos, seg))

    return kernel, padlen + 1


def lowpass_filter(
    values: ArrayLike,
    cutoff: float,
    step: float,
    order: int = 4,
    *,
    short_segments: ShortSegments = "keep",
) -> NDArray[np.float64]:
    r"""Zero-phase Butterworth low-pass filter.

    A digital Butterworth filter of order ``order`` is applied forward and
    backward (:func:`scipy.signal.sosfiltfilt`), giving zero phase shift and a
    squared magnitude response
    :math:`|H(f)|^2 = \left[1 + (f/f_c)^{2n}\right]^{-2}` (so the gain at the
    cutoff is 0.5, i.e. -6 dB).

    Parameters
    ----------
    values : array_like
        Curve values on a regular depth grid; non-finite samples are preserved.
    cutoff : float
        Cutoff frequency :math:`f_c` in cycles per depth unit. Vertical features
        thinner than about :math:`1/f_c` are attenuated. Must be below the
        Nyquist frequency ``0.5 / step``.
    step : float
        Sampling interval in depth units.
    order : int, optional
        Butterworth order (default 4); higher is sharper but rings more.
    short_segments : {"keep", "nan"}, optional
        What to do with valid runs too short for the filter's edge padding.

    Returns
    -------
    numpy.ndarray
        Filtered copy.

    Notes
    -----
    *Assumptions:* strictly regular sampling; the removed band is noise.
    *Geological implications:* unlike a boxcar it has a flat passband and a
    controllable cutoff, and being zero-phase it does **not** shift boundaries
    up or down. Because it is a sharp frequency cut, it rings (Gibbs-like
    oscillation) near abrupt boundaries and can undershoot/overshoot beside thin
    high-contrast beds. The effective vertical resolution after filtering is
    roughly :math:`1/(2 f_c)`; do not interpret beds thinner than that.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.arange(400) * 0.1                      # 0.1 m sampling
    >>> slow = np.sin(2 * np.pi * t / 20.0)           # 20 m wavelength
    >>> out = lowpass_filter(slow, cutoff=1.0, step=0.1)
    >>> bool(np.allclose(out[50:-50], slow[50:-50], atol=1e-3))
    True
    """
    if not step > 0:
        msg = f"step must be positive, got {step}."
        raise ValueError(msg)
    if int(order) != order or order < 1:
        msg = f"order must be a positive integer, got {order}."
        raise ValueError(msg)
    kernel, min_len = _lowpass_kernel(cutoff, step, int(order))
    return _filter_segments(values, kernel, min_len, short_segments)[0]


def smooth_curves(
    well: Well,
    method: SmoothMethod,
    curves: str | Iterable[str] | None = None,
    *,
    window: int | None = None,
    sigma: float | None = None,
    polyorder: int | None = None,
    cutoff: float | None = None,
    order: int | None = None,
    require_regular: bool = True,
    short_segments: ShortSegments = "keep",
    suffix: str | None = None,
) -> Well:
    """Smooth or low-pass filter curves of a well.

    See the matching function for the mathematics, assumptions and geological
    implications of each method: :func:`moving_average`, :func:`median_filter`,
    :func:`gaussian_smooth`, :func:`savgol_smooth`, :func:`lowpass_filter`.

    Parameters
    ----------
    well : Well
        Well to process (not modified).
    method : {"moving_average", "median", "gaussian", "savgol", "lowpass"}
        Filter.
    curves : str or iterable of str, optional
        Curves to filter (default: all).
    window : int, optional
        Odd window in samples (``moving_average``, ``median``, ``savgol``).
    sigma : float, optional
        Standard deviation in samples (``gaussian``).
    polyorder : int, optional
        Polynomial degree (``savgol``, default 2).
    cutoff : float, optional
        Cutoff in cycles per depth unit (``lowpass``).
    order : int, optional
        Butterworth order (``lowpass``, default 4).
    require_regular : bool, optional
        Refuse wells whose depth sampling is not regular (default). Set to
        ``False`` only if you accept that sample-space windows then correspond
        to varying thicknesses (``lowpass`` then uses the median step).
    short_segments : {"keep", "nan"}, optional
        What to do with valid runs shorter than the filter needs.
    suffix : str, optional
        Keep the originals and add filtered curves as ``<curve><suffix>``.

    Returns
    -------
    Well
        New well with the filter recorded in :attr:`Well.history`.

    Raises
    ------
    ValueError
        If parameters are missing, invalid, or not used by *method*.
    InvalidDepthError
        If depth is not strictly increasing, or is irregular while
        ``require_regular`` is ``True``.
    CurveNotFoundError
        If a named curve does not exist.
    DuplicateCurveError
        If a suffixed name is already in use.

    Examples
    --------
    >>> w = Well("W", [0.0, 1.0, 2.0, 3.0, 4.0], {"GR": [0.0, 0.0, 3.0, 0.0, 0.0]})
    >>> smooth_curves(w, "moving_average", window=3).get_curve("GR").tolist()
    [0.0, 1.0, 1.0, 1.0, 0.0]
    """
    if method not in SMOOTH_METHODS:
        msg = f"Unknown smoothing method {method!r}; use one of {SMOOTH_METHODS}."
        raise ValueError(msg)
    given = {
        "window": window,
        "sigma": sigma,
        "polyorder": polyorder,
        "cutoff": cutoff,
        "order": order,
    }
    uses = {
        "moving_average": {"window"},
        "median": {"window"},
        "gaussian": {"sigma"},
        "savgol": {"window", "polyorder"},
        "lowpass": {"cutoff", "order"},
    }[method]
    required = {"window", "sigma", "cutoff"} & uses
    for name in sorted(required):
        if given[name] is None:
            msg = f"Method {method!r} requires the parameter {name!r}."
            raise ValueError(msg)
    unused = sorted(k for k, v in given.items() if v is not None and k not in uses)
    if unused:
        msg = f"Parameter(s) {unused} are not used by method {method!r}."
        raise ValueError(msg)

    depth = well.depth
    _depth.check_strictly_increasing(np.asarray(depth))
    sampling = well.sampling
    if require_regular and not sampling.is_regular:
        msg = (
            "Depth sampling is not regular, but these filters work in sample space. "
            "Resample first (well.resample(step)), or pass require_regular=False "
            "if you accept distorted windows."
        )
        raise InvalidDepthError(msg)

    kernel: _Kernel
    min_len: int
    if method == "moving_average":
        assert window is not None
        _check_odd_window(window)
        kernel, min_len = _moving_average_kernel(window), window
    elif method == "median":
        assert window is not None
        _check_odd_window(window)
        kernel, min_len = _median_kernel(window), window
    elif method == "gaussian":
        assert sigma is not None
        if not sigma > 0:
            msg = f"sigma must be positive, got {sigma}."
            raise ValueError(msg)
        kernel, min_len = _gaussian_kernel(sigma), 2 * _gaussian_radius(sigma) + 1
    elif method == "savgol":
        assert window is not None
        po = 2 if polyorder is None else polyorder
        _check_odd_window(window, minimum=3)
        if po < 0 or po >= window:
            msg = f"polyorder must satisfy 0 <= polyorder < window, got {po}."
            raise ValueError(msg)
        kernel, min_len = _savgol_kernel(window, po), window
    else:
        assert cutoff is not None
        step = sampling.step
        if not np.isfinite(step):
            msg = "Cannot determine the sampling step (fewer than two depths)."
            raise InvalidDepthError(msg)
        ordr = 4 if order is None else order
        if int(ordr) != ordr or ordr < 1:
            msg = f"order must be a positive integer, got {order}."
            raise ValueError(msg)
        kernel, min_len = _lowpass_kernel(cutoff, step, int(ordr))

    names = resolve_curves(well, curves)
    results: dict[str, NDArray[np.float64]] = {}
    n_short = 0
    for n in names:
        out, short = _filter_segments(
            well.get_curve(n).to_numpy(), kernel, min_len, short_segments
        )
        results[n] = out
        n_short += short

    params: dict[str, Any] = {
        "method": method,
        **{k: v for k, v in given.items() if v is not None},
        "short_segments": short_segments,
        "require_regular": require_regular,
        "suffix": suffix,
    }
    note = f"{n_short} samples in valid runs shorter than {min_len} samples"
    note += " were left unchanged" if short_segments == "keep" else " were set to NaN"
    detail = ", ".join(f"{k}={v}" for k, v in given.items() if v is not None)
    return store_curves(
        well,
        results,
        suffix=suffix,
        operation="smooth_curves",
        parameters=params,
        notes=note,
        description_note=f"smoothed: {method}, {detail}",
    )
