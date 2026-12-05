"""GeoMatrix: Building Open Tools for Computational Geoscience.

GeoMatrix is a modular, scientifically validated Python library for well-log
and seismic data processing. Optional functionality is installed through extras,
for example ``pip install "geomatrix[well]"``.

Examples
--------
>>> import geomatrix
>>> isinstance(geomatrix.__version__, str)
True
"""

from geomatrix._version import __version__

__all__ = ["__version__"]
