"""Format checks of MIxS / BioSample cells, shared by every command that reads a metadata sheet.

Only the written form is checked: a date that exists in the calendar, coordinates
inside the globe, an ontology identifier, a country name. Whether the value is
true is not something this code can know.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

# Cells that say nothing at all.
BLANK_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})
# INSDC missing value terms (ENA, NCBI, DDBJ): the researcher states why there is no value.
DECLARED_MISSING = frozenset({
    "missing",
    "not applicable",
    "not collected",
    "not provided",
    "restricted access",
    "missing: control sample",
    "missing: sample group",
    "missing: synthetic construct",
    "missing: lab stock",
    "missing: third party data",
    "missing: data agreement established pre-2023",
    "missing: endangered species",
    "missing: human-identifiable",
})
ONTOLOGY_RE = re.compile(
    r"\b(?:(?:ENVO|UBERON|PO|PATO|MIXS|FOODON|CHEBI|BTO|PCO|AGRO|OBI)[:_]\d{5,9}|NCBITaxon[:_]\d{1,9})\b"
)
GEO_LOC_RE = re.compile(r"^[A-Za-z][A-Za-z\s.,()'-]+(?::\s*[^\t\r\n]+)?$")
_MIXS_LATLON_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([NS])\s+([0-9]+(?:\.[0-9]+)?)\s*([EW])\s*$",
    re.IGNORECASE,
)
_DEC_LATLON_RE = re.compile(
    r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*[, ]\s*(-?[0-9]+(?:\.[0-9]+)?)\s*$"
)


def one_line(text: str) -> str:
    """Line breaks and tabs, which a spreadsheet cell can have, as one space: they would break a TSV table."""
    return re.sub(r"\s*[\t\r\n\v\f]+\s*", " ", text).strip()


def cell_text(val: Any) -> str:
    """Text of a cell on one line; blank cells and tokens such as NA give an empty string, declared terms are kept."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    text = one_line(str(val))
    return "" if text.lower() in BLANK_TOKENS else text


def is_declared_missing(text: str) -> bool:
    return " ".join(text.split()).lower() in DECLARED_MISSING


def _parse_single_iso_date(token: str) -> tuple[bool, dt.date | None]:
    """Validate YYYY, YYYY-MM, YYYY-MM-DD, or ISO timestamp with real calendar bounds."""
    s = token.strip()
    if not s:
        return False, None
    # Strip optional time component for date part validation
    date_part = s.split("T", 1)[0] if "T" in s else s
    if "T" in s:
        time_part = s.split("T", 1)[1]
        if not re.match(r"^\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:?\d{2})?$", time_part):
            return False, None
        hh = int(time_part[0:2])
        mm = int(time_part[3:5])
        ss = int(time_part[6:8]) if len(time_part) >= 8 and time_part[5] == ":" else 0
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            return False, None

    parts = date_part.split("-")
    if len(parts) == 1 and re.match(r"^\d{4}$", parts[0]):
        y = int(parts[0])
        if 1900 <= y <= 2100:
            return True, dt.date(y, 1, 1)
        return False, None
    if len(parts) == 2 and re.match(r"^\d{4}$", parts[0]) and re.match(r"^\d{2}$", parts[1]):
        y, m = int(parts[0]), int(parts[1])
        if 1900 <= y <= 2100 and 1 <= m <= 12:
            return True, dt.date(y, m, 1)
        return False, None
    if (
        len(parts) == 3
        and re.match(r"^\d{4}$", parts[0])
        and re.match(r"^\d{2}$", parts[1])
        and re.match(r"^\d{2}$", parts[2])
    ):
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        if not (1900 <= y <= 2100):
            return False, None
        try:
            return True, dt.date(y, m, d)
        except ValueError:
            return False, None
    return False, None


def validate_iso_date(val: str) -> bool:
    """Validate ISO-8601 date or start/end interval with calendar checks."""
    s = val.strip()
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return False
        ok1, d1 = _parse_single_iso_date(parts[0])
        ok2, d2 = _parse_single_iso_date(parts[1])
        return bool(ok1 and ok2 and d1 is not None and d2 is not None and d1 <= d2)
    ok, _ = _parse_single_iso_date(s)
    return ok


def parse_lat_lon(val: str) -> tuple[bool, float | None, float | None]:
    """Parse MIxS (`23.5 S 46.6 W`) or decimal (`-23.5 -46.6`) coordinates with bounds."""
    s = val.strip()
    m = _MIXS_LATLON_RE.match(s)
    if m:
        lat = float(m.group(1))
        ns = m.group(2).upper()
        lon = float(m.group(3))
        ew = m.group(4).upper()
        if not (0.0 <= lat <= 90.0 and 0.0 <= lon <= 180.0):
            return False, None, None
        signed_lat = -lat if ns == "S" else lat
        signed_lon = -lon if ew == "W" else lon
        return True, round(signed_lat, 6), round(signed_lon, 6)
    m2 = _DEC_LATLON_RE.match(s)
    if m2:
        lat = float(m2.group(1))
        lon = float(m2.group(2))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return False, None, None
        return True, round(lat, 6), round(lon, 6)
    return False, None, None
