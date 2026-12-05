"""Exception hierarchy used throughout GeoForge.

All GeoForge-specific errors derive from :class:`GeoForgeError`, so callers can
catch library errors with a single ``except`` clause. Where it is natural, the
exceptions *also* derive from a built-in type (``ValueError``, ``KeyError``,
``ImportError``) so that conventional handling keeps working.
"""

from __future__ import annotations


class GeoForgeError(Exception):
    """Base class for all GeoForge errors."""


class WellDataError(GeoForgeError, ValueError):
    """Well data are structurally invalid (e.g. mismatched array lengths)."""


class InvalidDepthError(GeoForgeError, ValueError):
    """The depth axis is invalid or unsuitable for the requested operation."""


class CurveNotFoundError(GeoForgeError, KeyError):
    """A requested curve does not exist in the well."""

    def __str__(self) -> str:
        """Return the plain message (``KeyError`` would add quotes)."""
        return str(self.args[0]) if self.args else ""


class DuplicateCurveError(GeoForgeError, ValueError):
    """A curve with the same name already exists and would be overwritten."""


class LASError(GeoForgeError, ValueError):
    """A LAS file could not be read, validated or written."""


class UnsupportedFormatError(GeoForgeError, ValueError):
    """No reader/writer is registered for the requested file format."""


class OptionalDependencyError(GeoForgeError, ImportError):
    """An optional dependency required by a feature is not installed."""
