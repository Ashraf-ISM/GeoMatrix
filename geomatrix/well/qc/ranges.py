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
    "DTS": PhysicalRange(50.0, 600.0, "US/F", "Shear slowness"),
    "CALI": PhysicalRange(0.0, 40.0, "IN", "Caliper"),
    "BS": PhysicalRange(0.0, 40.0, "IN", "Bit size"),
    "RT": PhysicalRange(0.0, None, "OHMM", "Deep resistivity"),
    "RMED": PhysicalRange(0.0, None, "OHMM", "Medium resistivity"),
    "RXO": PhysicalRange(0.0, None, "OHMM", "Shallow/flushed resistivity"),
    "PEF": PhysicalRange(0.0, 15.0, "B/E", "Photoelectric factor"),
    "DRHO": PhysicalRange(-1.0, 1.0, "G/CC", "Density correction"),
}

#: Common mnemonics mapped to a curve family of :data:`COMMON_PHYSICAL_RANGES`.
MNEMONIC_FAMILIES: dict[str, str] = {
    "GR": "GR", "GRC": "GR", "GRD": "GR", "GR_EDTC": "GR", "SGR": "GR", "CGR": "GR",
    "SP": "SP",
    "RHOB": "RHOB", "RHOZ": "RHOB", "DEN": "RHOB",
    "DRHO": "DRHO", "HDRA": "DRHO", "DCOR": "DRHO",
    "NPHI": "NPHI", "TNPH": "NPHI", "CNC": "NPHI",
    "DT": "DT", "DTC": "DT", "DTCO": "DT",
    "DTS": "DTS", "DTSM": "DTS",
    "CALI": "CALI", "CAL": "CALI", "CALX": "CALI", "HCAL": "CALI",
    "BS": "BS", "BIT": "BS", "BITSIZE": "BS",
    "RT": "RT", "RD": "RT", "ILD": "RT", "LLD": "RT",
    "RDEP": "RT", "AT90": "RT", "RT90": "RT", "M2R9": "RT",
    "RMED": "RMED", "ILM": "RMED", "LLM": "RMED", "RM": "RMED",
    "AT30": "RMED", "M2R3": "RMED",
    "RXO": "RXO", "MSFL": "RXO", "SFLU": "RXO", "RS": "RXO",
    "LLS": "RXO", "AT10": "RXO", "M2R1": "RXO",
    "PEF": "PEF", "PEFZ": "PEF", "PE": "PEF",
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
    "B/E": "B/E", "B/ELEC": "B/E", "BARNS/E": "B/E",
    "MV": "MV",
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
