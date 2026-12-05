"""Exception hierarchy used throughout GeoMatrix.

All GeoMatrix-specific errors derive from :class:`GeoMatrixError`, so callers can
catch library errors with a single ``except`` clause. Where it is natural, the
exceptions *also* derive from a built-in type (``ValueError``, ``KeyError``,
``ImportError``) so that conventional handling keeps working.
"""

from __future__ import annotations


class GeoMatrixError(Exception):
    """Base class for all GeoMatrix errors."""


class WellDataError(GeoMatrixError, ValueError):
    """Well data are structurally invalid (e.g. mismatched array lengths)."""


class InvalidDepthError(GeoMatrixError, ValueError):
    """The depth axis is invalid or unsuitable for the requested operation."""


class CurveNotFoundError(GeoMatrixError, KeyError):
    """A requested curve does not exist in the well."""

    def __str__(self) -> str:
        """Return the plain message (``KeyError`` would add quotes)."""
        return str(self.args[0]) if self.args else ""


class DuplicateCurveError(GeoMatrixError, ValueError):
    """A curve with the same name already exists and would be overwritten."""


class LASError(GeoMatrixError, ValueError):
    """A LAS file could not be read, validated or written."""


class UnsupportedFormatError(GeoMatrixError, ValueError):
    """No reader/writer is registered for the requested file format."""


class OptionalDependencyError(GeoMatrixError, ImportError):
    """An optional dependency required by a feature is not installed."""
