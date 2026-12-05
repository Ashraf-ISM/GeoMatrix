"""Reference tables used by the QC report: unit spellings and plausible ranges.

.. important::
   The ranges below are **screening bounds**, deliberately generous, meant to
   catch clearly impossible values (a negative gamma ray, a 12 g/cc density).
   They are not standards, depend on the curve's *unit*, and do not mean values
   inside the range are correct. They are applied only when the curve's
   mnemonic is recognised **and** its unit matches; supply your own
   ``physical_ranges`` for anything else.
"""

from __future__ import annotations

from dataclasses import dataclass

from geomatrix.well.units import normalize_unit


@dataclass(frozen=True)
class PhysicalRange:
    """Plausible value range for a family of curves.

    Attributes
    ----------
    lower, upper : float or None
        Inclusive bounds (``None`` = unbounded on that side).
    unit : str
        Canonical unit in which the bounds are expressed.
    description : str
        Human-readable name of the measurement.
    """

    lower: float | None
    upper: float | None
    unit: str
    description: str


#: Plausible ranges by curve family (see the module warning).
COMMON_PHYSICAL_RANGES: dict[str, PhysicalRange] = {
    "GR": PhysicalRange(0.0, 500.0, "GAPI", "Gamma ray"),
    "RHOB": PhysicalRange(1.0, 3.5, "G/CC", "Bulk density"),
    "NPHI": PhysicalRange(-0.15, 1.0, "V/V", "Neutron porosity"),
    "DT": PhysicalRange(30.0, 250.0, "US/F", "Compressional slowness"),
    "CALI": PhysicalRange(0.0, 40.0, "IN", "Caliper"),
    "RT": PhysicalRange(0.0, None, "OHMM", "Deep resistivity"),
}

#: Common mnemonics mapped to a curve family of :data:`COMMON_PHYSICAL_RANGES`.
MNEMONIC_FAMILIES: dict[str, str] = {
    "GR": "GR", "GRC": "GR", "GRD": "GR", "GR_EDTC": "GR",
    "RHOB": "RHOB", "RHOZ": "RHOB", "DEN": "RHOB",
    "NPHI": "NPHI", "TNPH": "NPHI",
    "DT": "DT", "DTC": "DT", "DTCO": "DT",
    "CALI": "CALI", "CAL": "CALI", "CALX": "CALI",
    "RT": "RT", "RD": "RT", "ILD": "RT", "LLD": "RT", "RDEP": "RT",
}  # fmt: skip

# Alias spelling (upper case, no spaces) -> canonical unit.
_UNIT_ALIASES: dict[str, str] = {
    "GAPI": "GAPI", "API": "GAPI",
    "G/CC": "G/CC", "G/C3": "G/CC", "GM/CC": "G/CC", "G/CM3": "G/CC", "G/CM^3": "G/CC",
    "V/V": "V/V", "M3/M3": "V/V", "FRAC": "V/V", "DEC": "V/V", "FRACTION": "V/V",
    "US/F": "US/F", "US/FT": "US/F", "USEC/FT": "US/F", "USEC/F": "US/F",
    "IN": "IN", "INCH": "IN", "INCHES": "IN", "IN.": "IN",
    "OHMM": "OHMM", "OHM-M": "OHMM", "OHM.M": "OHMM", "OHM-METER": "OHMM",
    "OHMS": "OHMM", "OHM.METRE": "OHMM",
}  # fmt: skip


def canonical_unit(unit: str | None) -> str:
    """Return a canonical spelling of a curve unit (best effort).

    Known spellings are mapped to one form (``"g/cm3"`` -> ``"G/CC"``);
    unknown units are returned upper-cased with whitespace removed. An empty
    result means no unit.

    Examples
    --------
    >>> canonical_unit("g/cm3")
    'G/CC'
    >>> canonical_unit(" gAPI ")
    'GAPI'
    >>> canonical_unit("") == ""
    True
    """
    key = "".join(normalize_unit(unit).upper().split())
    return _UNIT_ALIASES.get(key, key)


def curve_family(mnemonic: str) -> str | None:
    """Return the curve family of a mnemonic, or ``None`` if not recognised.

    A trailing ``":<n>"`` added to duplicate mnemonics (``GR:1``) is ignored.

    Examples
    --------
    >>> curve_family("rhoz"), curve_family("GR:2"), curve_family("XYZ")
    ('RHOB', 'GR', None)
    """
    return MNEMONIC_FAMILIES.get(mnemonic.split(":")[0].strip().upper())
