"""Input/output for GeoMatrix data models."""

from geomatrix.io import well as well  # registers the built-in well formats
from geomatrix.io.base import (
    WellFormat,
    available_formats,
    get_format,
    read_well,
    register_format,
    write_well,
)

__all__ = [
    "WellFormat",
    "available_formats",
    "get_format",
    "read_well",
    "register_format",
    "well",
    "write_well",
]
