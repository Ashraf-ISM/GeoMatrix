"""Well-log file-format abstraction and registry.

Every supported format (LAS now; DLIS and others later) is implemented as a
subclass of :class:`WellFormat` and registered with :func:`register_format`.
Callers can then use the format-agnostic :func:`read_well` / :func:`write_well`,
which choose the format from an explicit name or the file extension.

Adding a format therefore never requires touching existing code::

    class MyFormat(WellFormat):
        name = "myfmt"
        extensions = (".mf",)

        def read(self, source, **options): ...

    register_format(MyFormat())
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from geomatrix.exceptions import UnsupportedFormatError

if TYPE_CHECKING:
    from geomatrix.well.models import Well

_REGISTRY: dict[str, WellFormat] = {}


class WellFormat(ABC):
    """Interface implemented by every well-log file format.

    Attributes
    ----------
    name : str
        Unique lowercase format name, e.g. ``"las"``.
    extensions : tuple of str
        Lowercase file extensions including the dot, e.g. ``(".las",)``.
    """

    name: ClassVar[str]
    extensions: ClassVar[tuple[str, ...]]

    @abstractmethod
    def read(self, source: str | PathLike[str] | Any, **options: Any) -> Well:
        """Read a :class:`~geomatrix.well.Well` from *source*."""

    def write(
        self, well: Well, destination: str | PathLike[str] | Any, **options: Any
    ) -> Path | None:
        """Write *well* to *destination*.

        The default implementation marks the format as read-only.

        Raises
        ------
        UnsupportedFormatError
            If the format does not support writing.
        """
        msg = f"The {self.name!r} format does not support writing."
        raise UnsupportedFormatError(msg)


def register_format(fmt: WellFormat, *, replace: bool = False) -> None:
    """Register a well-log format.

    Parameters
    ----------
    fmt : WellFormat
        Format instance.
    replace : bool, optional
        Allow replacing an existing registration of the same name.

    Raises
    ------
    ValueError
        If the name is already registered and ``replace`` is ``False``.
    """
    if fmt.name in _REGISTRY and not replace:
        msg = f"A format named {fmt.name!r} is already registered."
        raise ValueError(msg)
    _REGISTRY[fmt.name] = fmt


def available_formats() -> list[str]:
    """Return the names of the registered formats (sorted)."""
    return sorted(_REGISTRY)


def get_format(
    format: str | None = None, path: str | PathLike[str] | None = None
) -> WellFormat:
    """Look up a registered format by name or by file extension.

    Parameters
    ----------
    format : str, optional
        Explicit format name; takes precedence over *path*.
    path : path-like, optional
        File whose extension selects the format.

    Raises
    ------
    UnsupportedFormatError
        If nothing matches.
    """
    if format is not None:
        try:
            return _REGISTRY[format.lower()]
        except KeyError:
            msg = f"Unknown well format {format!r}. Available: {available_formats()}."
            raise UnsupportedFormatError(msg) from None
    if path is None:
        msg = "Provide either 'format' or 'path'."
        raise UnsupportedFormatError(msg)
    ext = Path(path).suffix.lower()
    for fmt in _REGISTRY.values():
        if ext in fmt.extensions:
            return fmt
    msg = (
        f"Cannot infer the well format from extension {ext!r}. "
        f"Pass format=... (available: {available_formats()})."
    )
    raise UnsupportedFormatError(msg)


def read_well(
    source: str | PathLike[str], format: str | None = None, **options: Any
) -> Well:
    """Read a well using the format given by name or inferred from the extension.

    Parameters
    ----------
    source : path-like
        File to read.
    format : str, optional
        Format name, e.g. ``"las"``.
    **options
        Passed to the format's reader.

    Returns
    -------
    Well
        The loaded well.

    Raises
    ------
    UnsupportedFormatError
        If the format is unknown or cannot be inferred.
    """
    return get_format(format, source).read(source, **options)


def write_well(
    well: Well,
    destination: str | PathLike[str],
    format: str | None = None,
    **options: Any,
) -> Path | None:
    """Write a well using the format given by name or inferred from the extension.

    Raises
    ------
    UnsupportedFormatError
        If the format is unknown, cannot be inferred, or is read-only.
    """
    return get_format(format, destination).write(well, destination, **options)
