"""CSV parsing/statistics and dependency-free PNG bar charts.

Public API
----------
``parse_csv(text) -> list[dict[str, str]]``
    Rows keyed by (stripped) header names.  Accepts ``str`` or UTF-8
    ``bytes``; delimiter is sniffed among comma/semicolon/tab/pipe.
    Missing cells become ``""``; surplus cells are joined under
    ``"_extra"``; duplicate headers get ``_2``, ``_3`` ... suffixes.

``csv_stats(text) -> dict``
    ``{"rows": int, "columns": [str], "numeric": {column:
    {"count", "mean", "median", "min", "max", "stdev"}}, "summary":
    str}`` where ``stdev`` is the *sample* standard deviation (0.0 for
    a single value) and ``summary`` is a ready-to-send Arabic text.
    A column is numeric when every non-empty cell parses as a number
    (Arabic-Indic digits, thousands separators, ``%`` and decimal
    commas are understood).

``bar_chart_png(labels, values, title="", width=800, height=500) -> bytes``
    A valid RGB PNG written with only ``zlib``/``struct`` (no PIL).
    Negative values are supported.  Chart text uses a tiny built-in
    3x5 bitmap font: ASCII letters/digits/punctuation only, other
    characters render as blank space (send the Arabic caption as the
    message text instead).

``chart_from_csv(text, label_col, value_col, title="") -> bytes``
    ``label_col``/``value_col`` are header names or 0-based indexes.
    Rows whose value cell is not numeric are skipped.
"""

from __future__ import annotations

import csv
import io
import math
import statistics
import struct
import zlib

__all__ = ["parse_csv", "csv_stats", "bar_chart_png", "chart_from_csv"]

_MAX_BARS = 100


# ---------------------------------------------------------------- CSV

def _as_text(text: str | bytes) -> str:
    if isinstance(text, (bytes, bytearray)):
        return bytes(text).decode("utf-8-sig")
    if not isinstance(text, str):
        raise TypeError("expected str or bytes")
    return text.lstrip("\ufeff")


def parse_csv(text: str | bytes) -> list[dict[str, str]]:
    text = _as_text(text)
    if not text.strip():
        return []
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    raw = [row for row in reader if any(cell.strip() for cell in row)]
    if not raw:
        return []
    headers: list[str] = []
    seen: dict[str, int] = {}
    for i, h in enumerate(raw[0]):
        name = h.strip() or f"column_{i + 1}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name}_{seen[name]}"
        headers.append(name)
    rows: list[dict[str, str]] = []
    for cells in raw[1:]:
        row: dict[str, str] = {}
        for i, name in enumerate(headers):
            row[name] = cells[i].strip() if i < len(cells) else ""
        if len(cells) > len(headers):
            row["_extra"] = delimiter.join(
                c.strip() for c in cells[len(headers):])
        rows.append(row)
    return rows


_DIGIT_MAP = {}
for _i in range(10):
    _DIGIT_MAP[chr(0x660 + _i)] = str(_i)   # Arabic-Indic ٠-٩
    _DIGIT_MAP[chr(0x6F0 + _i)] = str(_i)   # Eastern Arabic ۰-۹


def _parse_number(cell: str) -> float | None:
    s = "".join(_DIGIT_MAP.get(ch, ch) for ch in str(cell)).strip()
    s = s.replace("٬", "").replace("٫", ".").replace("\u00a0", "")
    if s.endswith("%") or s.endswith("٪"):
        s = s[:-1].strip()
    if not s:
        return None
    if "," in s and "." not in s:
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) \
                and parts[0].lstrip("-+").isdigit():
            s = s.replace(",", "")          # 1,234,567 thousands
        elif len(parts) == 2:
            s = s.replace(",", ".")         # 1,5 decimal comma
        else:
            s = s.replace(",", "")
    else:
        s = s.replace(",", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _fmt(x: float) -> str:
    return f"{x:,.4g}"


def csv_stats(text: str | bytes) -> dict:
    rows = parse_csv(text)
    columns = list(rows[0].keys()) if rows else []
    if not rows:
        # Header-only / empty input: still report the header if present.
        stripped = _as_text(text).strip()
        if stripped:
            first = parse_csv(stripped.splitlines()[0] + "\n,")
            columns = [c for c in (list(first[0].keys()) if first else [])
                       if c != "_extra"]
        return {"rows": 0, "columns": columns, "numeric": {},
                "summary": "لا توجد صفوف بيانات في الملف."}
    numeric: dict[str, dict] = {}
    for col in columns:
        if col == "_extra":
            continue
        values: list[float] = []
        is_numeric = True
        for row in rows:
            cell = row.get(col, "")
            if cell == "":
                continue
            value = _parse_number(cell)
            if value is None:
                is_numeric = False
                break
            values.append(value)
        if is_numeric and values:
            numeric[col] = {
                "count": len(values),
                "mean": statistics.fmean(values),
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
    lines = [f"عدد الصفوف: {len(rows)}، عدد الأعمدة: {len(columns)}."]
    if numeric:
        lines.append("الأعمدة الرقمية:")
        for col, s in numeric.items():
            lines.append(
                f"• {col}: العدد {s['count']}، المتوسط {_fmt(s['mean'])}، "
                f"الوسيط {_fmt(s['median'])}، الأدنى {_fmt(s['min'])}، "
                f"الأعلى {_fmt(s['max'])}، الانحراف المعياري {_fmt(s['stdev'])}")
    else:
        lines.append("لا توجد أعمدة رقمية.")
    return {"rows": len(rows), "columns": columns, "numeric": numeric,
            "summary": "\n".join(lines)}


# ------------------------------------------------------- PNG bar chart

_FONT = {
    "A": (" # ", "# #", "###", "# #", "# #"),
    "B": ("## ", "# #", "## ", "# #", "## "),
    "C": (" ##", "#  ", "#  ", "#  ", " ##"),
    "D": ("## ", "# #", "# #", "# #", "## "),
    "E": ("###", "#  ", "## ", "#  ", "###"),
    "F": ("###", "#  ", "## ", "#  ", "#  "),
    "G": (" ##", "#  ", "# #", "# #", " ##"),
    "H": ("# #", "# #", "###", "# #", "# #"),
    "I": ("###", " # ", " # ", " # ", "###"),
    "J": ("  #", "  #", "  #", "# #", " # "),
    "K": ("# #", "# #", "## ", "# #", "# #"),
    "L": ("#  ", "#  ", "#  ", "#  ", "###"),
    "M": ("# #", "###", "# #", "# #", "# #"),
    "N": ("# #", "###", "###", "# #", "# #"),
    "O": (" # ", "# #", "# #", "# #", " # "),
    "P": ("## ", "# #", "## ", "#  ", "#  "),
    "Q": (" # ", "# #", "# #", "# #", " ##"),
    "R": ("## ", "# #", "## ", "# #", "# #"),
    "S": (" ##", "#  ", " # ", "  #", "## "),
    "T": ("###", " # ", " # ", " # ", " # "),
    "U": ("# #", "# #", "# #", "# #", " # "),
    "V": ("# #", "# #", "# #", " # ", " # "),
    "W": ("# #", "# #", "# #", "###", "# #"),
    "X": ("# #", "# #", " # ", "# #", "# #"),
    "Y": ("# #", "# #", " # ", " # ", " # "),
    "Z": ("###", "  #", " # ", "#  ", "###"),
    "0": ("###", "# #", "# #", "# #", "###"),
    "1": (" # ", "## ", " # ", " # ", "###"),
    "2": ("## ", "  #", " # ", "#  ", "###"),
    "3": ("## ", "  #", " # ", "  #", "## "),
    "4": ("# #", "# #", "###", "  #", "  #"),
    "5": ("###", "#  ", "## ", "  #", "## "),
    "6": (" ##", "#  ", "## ", "# #", " # "),
    "7": ("###", "  #", " # ", " # ", " # "),
    "8": (" # ", "# #", " # ", "# #", " # "),
    "9": (" # ", "# #", " ##", "  #", "## "),
    ".": ("   ", "   ", "   ", "   ", " # "),
    ",": ("   ", "   ", "   ", " # ", "#  "),
    "-": ("   ", "   ", "###", "   ", "   "),
    "+": ("   ", " # ", "###", " # ", "   "),
    ":": ("   ", " # ", "   ", " # ", "   "),
    "%": ("# #", "  #", " # ", "#  ", "# #"),
    "(": ("  #", " # ", " # ", " # ", "  #"),
    ")": ("#  ", " # ", " # ", " # ", "#  "),
    "/": ("  #", "  #", " # ", "#  ", "#  "),
    "_": ("   ", "   ", "   ", "   ", "###"),
    "?": ("## ", "  #", " # ", "   ", " # "),
    " ": ("   ", "   ", "   ", "   ", "   "),
}
_PALETTE = [
    (33, 150, 243), (76, 175, 80), (255, 152, 0), (156, 39, 176),
    (244, 67, 54), (0, 188, 212), (255, 193, 7), (63, 81, 181),
]


class _Canvas:
    def __init__(self, width: int, height: int, bg=(255, 255, 255)):
        self.w, self.h = width, height
        self.px = bytearray(bytes(bg) * width * height)

    def rect(self, x: int, y: int, w: int, h: int, color) -> None:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.w, x + w), min(self.h, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        row = bytes(color) * (x1 - x0)
        for yy in range(y0, y1):
            off = (yy * self.w + x0) * 3
            self.px[off:off + len(row)] = row

    def text(self, x: int, y: int, s: str, scale: int = 2,
             color=(33, 33, 33)) -> int:
        """Draw *s* with its top-left at (x, y); return pixel width."""
        cx = x
        for ch in str(s).upper():
            glyph = _FONT.get(ch, _FONT[" "])
            for gy, line in enumerate(glyph):
                for gx, bit in enumerate(line):
                    if bit == "#":
                        self.rect(cx + gx * scale, y + gy * scale,
                                  scale, scale, color)
            cx += 4 * scale
        return cx - x - scale if s else 0

    def text_centered(self, cx: int, y: int, s: str, scale: int = 2,
                      color=(33, 33, 33), max_width: int | None = None) -> None:
        s = str(s)
        if max_width is not None:
            max_chars = max(1, (max_width // (4 * scale)))
            if len(s) > max_chars:
                s = s[:max_chars]
        width = len(s) * 4 * scale - scale if s else 0
        self.text(cx - width // 2, y, s, scale, color)

    def png(self) -> bytes:
        raw = b"".join(
            b"\x00" + bytes(self.px[y * self.w * 3:(y + 1) * self.w * 3])
            for y in range(self.h))

        def chunk(kind: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(raw, 6))
                + chunk(b"IEND", b""))


def bar_chart_png(labels, values, title: str = "", width: int = 800,
                  height: int = 500) -> bytes:
    labels = [str(x) for x in labels]
    values = [float(v) for v in values]
    if len(labels) != len(values):
        raise ValueError("labels and values must have the same length")
    if not values:
        raise ValueError("at least one value is required")
    if len(values) > _MAX_BARS:
        raise ValueError(f"at most {_MAX_BARS} bars are supported")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("values must be finite numbers")
    if width < 320 or height < 240:
        raise ValueError("chart must be at least 320x240")

    canvas = _Canvas(width, height)
    left, right, top, bottom = 76, width - 24, 58, height - 64
    plot_w, plot_h = right - left, bottom - top
    lo = min(0.0, min(values))
    hi = max(0.0, max(values))
    if hi == lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.08
    lo -= pad if lo < 0 else 0.0
    hi += pad

    def y_of(v: float) -> int:
        return int(bottom - (v - lo) / (hi - lo) * plot_h)

    if title:
        canvas.text_centered(width // 2, 16, title, scale=3,
                             max_width=width - 32)
    # Gridlines + y-axis labels (5 ticks).
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = y_of(v)
        canvas.rect(left, y, plot_w, 1, (224, 224, 224))
        label = f"{v:.4g}"
        canvas.text(left - 8 - (len(label) * 8 - 2), y - 5, label, scale=2,
                    color=(97, 97, 97))
    # Axes and zero line.
    canvas.rect(left, top, 2, plot_h, (158, 158, 158))
    canvas.rect(left, y_of(0.0), plot_w, 2, (117, 117, 117))

    slot = plot_w / len(values)
    bar_w = max(2, int(slot * 0.62))
    label_scale = 2 if slot >= 44 else 1
    zero_y = y_of(0.0)
    for i, (label, value) in enumerate(zip(labels, values)):
        cx = int(left + slot * i + slot / 2)
        y = y_of(value)
        bar_top, bar_h = min(y, zero_y), max(1, abs(zero_y - y))
        canvas.rect(cx - bar_w // 2, bar_top, bar_w, bar_h,
                    _PALETTE[i % len(_PALETTE)])
        value_text = f"{value:.4g}"
        vy = bar_top - 16 if value >= 0 else bar_top + bar_h + 6
        canvas.text_centered(cx, vy, value_text, scale=2,
                             max_width=max(32, int(slot) + 24))
        canvas.text_centered(cx, bottom + 12, label or str(i + 1),
                             scale=label_scale,
                             max_width=max(16, int(slot) - 2))
    return canvas.png()


def chart_from_csv(text: str | bytes, label_col, value_col,
                   title: str = "") -> bytes:
    rows = parse_csv(text)
    if not rows:
        raise ValueError("CSV has no data rows")
    columns = list(rows[0].keys())

    def resolve(col) -> str:
        if isinstance(col, int) and not isinstance(col, bool):
            if -len(columns) <= col < len(columns):
                return columns[col]
            raise ValueError(f"column index out of range: {col}")
        if col in columns:
            return col
        raise ValueError(f"unknown column {col!r}; columns are {columns}")

    label_name, value_name = resolve(label_col), resolve(value_col)
    labels, values = [], []
    for row in rows:
        value = _parse_number(row.get(value_name, ""))
        if value is None:
            continue
        labels.append(row.get(label_name, ""))
        values.append(value)
    if not values:
        raise ValueError(f"column {value_name!r} has no numeric values")
    return bar_chart_png(labels, values,
                         title=title or f"{value_name} by {label_name}")
