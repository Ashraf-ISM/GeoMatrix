"""Curve normalisation with explicit, reusable transformation parameters.

A :class:`Normalizer` separates *fitting* (learning the parameters from data)
from *transforming*. That matters for machine learning: fit on the training wells
only, then apply the same parameters to validation/test wells, so no information
leaks from the held-out wells. The fitted parameters are exposed
(:attr:`Normalizer.params`), stored in the processed well's
:attr:`~geomatrix.well.Well.history`, and can be serialised
(:meth:`Normalizer.to_dict`) so a transformation is exactly reproducible and
reversible (:meth:`Normalizer.inverse_transform`).

All methods ignore non-finite samples when fitting, preserve them when
transforming, and treat each curve independently.

.. warning::
   Normalising well logs across wells can remove genuine differences (e.g. a
   shaly well versus a clean sand well), and per-curve scaling destroys physical
   units. Use it for model input, not for petrophysical interpretation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from geomatrix.exceptions import CurveNotFoundError
from geomatrix.utils.serialization import to_jsonable
from geomatrix.well.models import Well
from geomatrix.well.preprocessing._common import store_curves

NormalizeMethod = Literal["minmax", "standard", "robust", "quantile"]
NORMALIZE_METHODS: tuple[str, ...] = ("minmax", "standard", "robust", "quantile")

#: Probabilities are clipped to ``[eps, 1 - eps]`` before the normal quantile.
_EPS = 1e-7


def _scale_or_one(value: float) -> float:
    return float(value) if np.isfinite(value) and value != 0 else 1.0


class Normalizer:
    r"""Fit, apply and invert per-curve normalisation.

    Methods
    -------
    ``"minmax"``
        :math:`x' = a + (b-a)\,\dfrac{x - x_{\min}}{x_{\max}-x_{\min}}` mapping
        the fitted range to ``feature_range`` :math:`[a, b]`. Sensitive to
        outliers (one extreme value compresses everything else).
    ``"standard"``
        :math:`x' = (x - \mu)/\sigma` with the population standard deviation
        (``ddof=0``, as in scikit-learn). Assumes a roughly symmetric
        distribution; sensitive to outliers.
    ``"robust"``
        :math:`x' = (x - \tilde{x})/(Q_{hi} - Q_{lo})` using the median and the
        ``quantile_range`` percentiles (default IQR, 25-75 %). Not distorted by
        outliers.
    ``"quantile"``
        Maps each value to its empirical cumulative probability (uniform on
        [0, 1]) or, with ``output_distribution="normal"``, to the corresponding
        standard-normal quantile. Monotonic and fully outlier-robust, but
        non-linear: it destroys the shape and spacing of the original
        distribution. Values outside the fitted range are clipped to the
        extremes (0 and 1, or about +/-5.2 for the normal output); the inverse is
        therefore only exact inside the fitted range and approximate where the
        fitted data contain ties.

    A constant curve (zero scale) is given scale 1 so that it maps to a constant
    rather than producing NaN/inf.

    Parameters
    ----------
    method : {"minmax", "standard", "robust", "quantile"}
        Normalisation method.
    feature_range : tuple of float, optional
        Target range of ``"minmax"`` (default ``(0, 1)``).
    quantile_range : tuple of float, optional
        Percentiles ``(low, high)`` of ``"robust"`` (default ``(25, 75)``).
    n_quantiles : int, optional
        Number of reference quantiles of ``"quantile"`` (default 1000, reduced
        to the number of valid samples if smaller).
    output_distribution : {"uniform", "normal"}, optional
        Target distribution of ``"quantile"``.

    Examples
    --------
    >>> w = Well("W", [1.0, 2.0, 3.0], {"GR": [10.0, 20.0, 30.0]})
    >>> norm = Normalizer("minmax").fit(w)
    >>> norm.transform(w).get_curve("GR").tolist()
    [0.0, 0.5, 1.0]
    """

    def __init__(
        self,
        method: NormalizeMethod = "standard",
        *,
        feature_range: tuple[float, float] = (0.0, 1.0),
        quantile_range: tuple[float, float] = (25.0, 75.0),
        n_quantiles: int = 1000,
        output_distribution: Literal["uniform", "normal"] = "uniform",
    ) -> None:
        if method not in NORMALIZE_METHODS:
            msg = f"Unknown method {method!r}; use one of {NORMALIZE_METHODS}."
            raise ValueError(msg)
        a, b = feature_range
        if not a < b:
            msg = f"feature_range must have low < high, got {feature_range}."
            raise ValueError(msg)
        lo, hi = quantile_range
        if not 0 <= lo < hi <= 100:
            msg = (
                "quantile_range must satisfy 0 <= low < high <= 100, "
                f"got {quantile_range}."
            )
            raise ValueError(msg)
        if n_quantiles < 2:
            msg = "n_quantiles must be at least 2."
            raise ValueError(msg)
        if output_distribution not in ("uniform", "normal"):
            msg = "output_distribution must be 'uniform' or 'normal'."
            raise ValueError(msg)
        self.method: NormalizeMethod = method
        self.feature_range = (float(a), float(b))
        self.quantile_range = (float(lo), float(hi))
        self.n_quantiles = int(n_quantiles)
        self.output_distribution: Literal["uniform", "normal"] = output_distribution
        self._params: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ state
    @property
    def is_fitted(self) -> bool:
        """``True`` once :meth:`fit` has learned parameters for any curve."""
        return bool(self._params)

    @property
    def fitted_curves(self) -> list[str]:
        """Names of the curves this normalizer was fitted on."""
        return list(self._params)

    @property
    def params(self) -> dict[str, dict[str, Any]]:
        """Fitted parameters per curve (a deep copy; JSON-friendly values)."""
        return {c: {k: _copy(v) for k, v in p.items()} for c, p in self._params.items()}

    def settings(self) -> dict[str, Any]:
        """Return the constructor settings as a dictionary."""
        return {
            "method": self.method,
            "feature_range": list(self.feature_range),
            "quantile_range": list(self.quantile_range),
            "n_quantiles": self.n_quantiles,
            "output_distribution": self.output_distribution,
        }

    # -------------------------------------------------------------------- fit
    def fit(
        self,
        source: Well | Iterable[Well],
        curves: str | Iterable[str] | None = None,
    ) -> Normalizer:
        """Learn the parameters from one well or from several wells pooled.

        Parameters
        ----------
        source : Well or iterable of Well
            Training data. For several wells (e.g. a ``WellCollection``) the
            valid samples of each curve are pooled across the wells that have
            it. To avoid leakage, pass **only training wells**.
        curves : str or iterable of str, optional
            Curves to fit (default: every curve found in any well).

        Returns
        -------
        Normalizer
            ``self``, for chaining.

        Raises
        ------
        CurveNotFoundError
            If a requested curve is in none of the wells.
        ValueError
            If a curve has too few valid samples (none, or fewer than two for
            ``"quantile"``).
        """
        wells = [source] if isinstance(source, Well) else list(source)
        if curves is None:
            names = list(dict.fromkeys(c for w in wells for c in w.curves))
        else:
            names = [curves] if isinstance(curves, str) else list(dict.fromkeys(curves))
        params: dict[str, dict[str, Any]] = {}
        for name in names:
            parts = [w.get_curve(name).to_numpy() for w in wells if name in w]
            if not parts:
                msg = f"Curve {name!r} was not found in any of the wells."
                raise CurveNotFoundError(msg)
            values = np.concatenate(parts)
            values = values[np.isfinite(values)]
            need = 2 if self.method == "quantile" else 1
            if values.size < need:
                msg = (
                    f"Curve {name!r} has too few valid samples ({values.size}) to fit."
                )
                raise ValueError(msg)
            unit = next((w.get_curve_info(name).unit for w in wells if name in w), "")
            params[name] = {
                **self._fit_values(values),
                "n_valid": int(values.size),
                "unit": unit,
            }
        self._params = params
        return self

    def _fit_values(self, v: NDArray[np.float64]) -> dict[str, Any]:
        if self.method == "minmax":
            lo, hi = float(v.min()), float(v.max())
            return {"min": lo, "max": hi, "scale": _scale_or_one(hi - lo)}
        if self.method == "standard":
            return {"mean": float(v.mean()), "scale": _scale_or_one(v.std(ddof=0))}
        if self.method == "robust":
            q_lo, q_hi = np.percentile(v, list(self.quantile_range))
            return {
                "center": float(np.median(v)),
                "q_low": float(q_lo),
                "q_high": float(q_hi),
                "scale": _scale_or_one(q_hi - q_lo),
            }
        n_q = max(2, min(self.n_quantiles, int(v.size)))
        refs = np.linspace(0.0, 1.0, n_q)
        return {"quantiles": np.quantile(v, refs).tolist()}

    # -------------------------------------------------------------- transform
    def _forward(
        self, x: NDArray[np.float64], p: Mapping[str, Any]
    ) -> NDArray[np.float64]:
        if self.method == "minmax":
            a, b = self.feature_range
            return np.asarray(
                a + (b - a) * (x - p["min"]) / p["scale"], dtype=np.float64
            )
        if self.method == "standard":
            return np.asarray((x - p["mean"]) / p["scale"], dtype=np.float64)
        if self.method == "robust":
            return np.asarray((x - p["center"]) / p["scale"], dtype=np.float64)
        q = np.asarray(p["quantiles"], dtype=np.float64)
        ref = np.linspace(0.0, 1.0, q.size)
        lower = np.interp(x, q, ref)
        upper = -np.interp(-x, -q[::-1], -ref[::-1])
        out = 0.5 * (lower + upper)
        out = np.where(x <= q[0], 0.0, out)
        out = np.where(x >= q[-1], 1.0, out)
        if self.output_distribution == "normal":
            out = ndtri(np.clip(out, _EPS, 1.0 - _EPS))
        return np.asarray(out)

    def _backward(
        self, z: NDArray[np.float64], p: Mapping[str, Any]
    ) -> NDArray[np.float64]:
        if self.method == "minmax":
            a, b = self.feature_range
            return np.asarray(
                p["min"] + (z - a) / (b - a) * p["scale"], dtype=np.float64
            )
        if self.method == "standard":
            return np.asarray(z * p["scale"] + p["mean"], dtype=np.float64)
        if self.method == "robust":
            return np.asarray(z * p["scale"] + p["center"], dtype=np.float64)
        q = np.asarray(p["quantiles"], dtype=np.float64)
        ref = np.linspace(0.0, 1.0, q.size)
        u = ndtr(z) if self.output_distribution == "normal" else np.clip(z, 0.0, 1.0)
        return np.asarray(np.interp(u, ref, q))

    def _select(
        self,
        well: Well,
        curves: str | Iterable[str] | None,
        missing: Literal["raise", "ignore"],
    ) -> list[str]:
        if not self.is_fitted:
            msg = "This Normalizer has not been fitted yet; call fit() first."
            raise ValueError(msg)
        if missing not in ("raise", "ignore"):
            msg = "missing must be 'raise' or 'ignore'."
            raise ValueError(msg)
        if curves is None:
            return [c for c in self._params if c in well]
        names = [curves] if isinstance(curves, str) else list(dict.fromkeys(curves))
        keep: list[str] = []
        for n in names:
            if n not in self._params:
                if missing == "raise":
                    msg = (
                        f"Curve {n!r} was not fitted; "
                        f"fitted curves: {self.fitted_curves}."
                    )
                    raise ValueError(msg)
                continue
            if n not in well:
                if missing == "raise":
                    well.get_curve_info(n)  # raises CurveNotFoundError
                continue
            keep.append(n)
        return keep

    def transform(
        self,
        well: Well,
        curves: str | Iterable[str] | None = None,
        *,
        suffix: str | None = None,
        missing: Literal["raise", "ignore"] = "raise",
    ) -> Well:
        """Normalise curves of *well* with the fitted parameters.

        Parameters
        ----------
        well : Well
            Well to transform (not modified).
        curves : str or iterable of str, optional
            Curves to transform. Default: every fitted curve the well has.
        suffix : str, optional
            Keep the original curves and add normalised ones as
            ``<curve><suffix>`` (e.g. ``"_N"``).
        missing : {"raise", "ignore"}, optional
            For an explicit *curves* list: error on, or skip, curves that are
            not fitted or not in the well.

        Returns
        -------
        Well
            New well. Normalised curves are dimensionless (unit ``""``), their
            description notes the method, and the full parameters are recorded in
            :attr:`Well.history`.

        Raises
        ------
        ValueError
            If the normalizer is not fitted or a curve was not fitted.
        CurveNotFoundError
            If a requested curve is not in the well.
        DuplicateCurveError
            If a suffixed name is already in use.
        """
        names = self._select(well, curves, missing)
        results: dict[str, NDArray[np.float64]] = {}
        for n in names:
            x = well.get_curve(n).to_numpy()
            out = x.copy()
            ok = np.isfinite(x)
            out[ok] = self._forward(x[ok], self._params[n])
            results[n] = out
        return store_curves(
            well,
            results,
            suffix=suffix,
            operation="normalize",
            parameters={
                **self.settings(),
                "suffix": suffix,
                "params": to_jsonable({n: self._params[n] for n in names}),
            },
            description_note=f"normalised: {self.method}",
            unit="",
        )

    def inverse_transform(
        self,
        well: Well,
        curves: str | Iterable[str] | None = None,
        *,
        missing: Literal["raise", "ignore"] = "raise",
    ) -> Well:
        """Map normalised curves back to their original scale (in place).

        The curves must carry the *same names* as when fitted (use the default
        in-place :meth:`transform`, or rename suffixed curves first). The unit
        recorded at fit time is restored.

        Raises
        ------
        ValueError
            If the normalizer is not fitted or a curve was not fitted.
        CurveNotFoundError
            If a requested curve is not in the well.
        """
        names = self._select(well, curves, missing)
        results: dict[str, NDArray[np.float64]] = {}
        for n in names:
            z = well.get_curve(n).to_numpy()
            out = z.copy()
            ok = np.isfinite(z)
            out[ok] = self._backward(z[ok], self._params[n])
            results[n] = out
        well_out = store_curves(
            well,
            results,
            suffix=None,
            operation="inverse_normalize",
            parameters={**self.settings(), "curves": list(names)},
            description_note=f"normalisation reversed: {self.method}",
        )
        units = {n: str(self._params[n].get("unit", "")) for n in names}
        for n, u in units.items():
            well_out = well_out.update_curve_info(n, unit=u)
        return well_out

    def fit_transform(
        self,
        well: Well,
        curves: str | Iterable[str] | None = None,
        *,
        suffix: str | None = None,
    ) -> Well:
        """Fit on *well* and transform it (convenience for single-well use)."""
        return self.fit(well, curves).transform(well, curves, suffix=suffix)

    # ---------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        """Return settings and fitted parameters as a JSON-serialisable dict."""
        return {"settings": self.settings(), "params": to_jsonable(self._params)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Normalizer:
        """Rebuild a normalizer from :meth:`to_dict` output.

        Raises
        ------
        KeyError
            If required keys are missing.
        """
        s = data["settings"]
        norm = cls(
            s["method"],
            feature_range=tuple(s["feature_range"]),
            quantile_range=tuple(s["quantile_range"]),
            n_quantiles=s["n_quantiles"],
            output_distribution=s["output_distribution"],
        )
        norm._params = {c: dict(p) for c, p in data["params"].items()}
        return norm

    def __repr__(self) -> str:
        """Return a short description."""
        state = f"fitted on {self.fitted_curves}" if self.is_fitted else "not fitted"
        return f"Normalizer(method={self.method!r}, {state})"


def _copy(value: Any) -> Any:
    return list(value) if isinstance(value, list) else value


def normalize_curves(
    well: Well,
    method: NormalizeMethod = "standard",
    curves: str | Iterable[str] | None = None,
    *,
    suffix: str | None = None,
    **options: Any,
) -> Well:
    """Fit a :class:`Normalizer` on *well* and apply it to the same well.

    For cross-well or train/test workflows use :class:`Normalizer` directly so
    the parameters are fitted on the training wells only.

    Parameters
    ----------
    well : Well
        Well to normalise (not modified).
    method : {"minmax", "standard", "robust", "quantile"}, optional
        Normalisation method.
    curves : str or iterable of str, optional
        Curves to normalise (default: all).
    suffix : str, optional
        Keep the originals and add ``<curve><suffix>``.
    **options
        Passed to :class:`Normalizer` (``feature_range``, ``quantile_range``,
        ``n_quantiles``, ``output_distribution``).

    Returns
    -------
    Well
        Normalised well; parameters are recorded in its history.
    """
    return Normalizer(method, **options).fit_transform(well, curves, suffix=suffix)


__all__ = [
    "NORMALIZE_METHODS",
    "NormalizeMethod",
    "Normalizer",
    "normalize_curves",
]
