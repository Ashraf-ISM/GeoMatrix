"""GeoForge: Building Open Tools for Computational Geoscience.

GeoForge is a modular, scientifically validated Python library for well-log
and seismic data processing. Optional functionality is installed through extras,
for example ``pip install "geoforge[well]"``.

Examples
--------
>>> import geoforge
>>> isinstance(geoforge.__version__, str)
True
"""

from geoforge._version import __version__

__all__ = ["__version__"]
