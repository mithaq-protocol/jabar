"""Minimal, valid OOXML writers (docx / xlsx / pptx), stdlib only.

Public API (all return ``bytes`` ready to send as a Telegram document)
---------------------------------------------------------------------
``make_docx(title, paragraphs)``
    ``paragraphs`` is a list of strings (a single string is split on
    blank lines).  Lines starting with ``# `` / ``## `` become
    Heading 1 / Heading 2.  Arabic paragraphs get RTL runs.

``make_xlsx(rows, sheet_name="Sheet1")``
    ``rows`` is a list of row sequences (or a list of dicts, whose keys
    become the header row).  ``int``/``float``/``Decimal`` become number
    cells, ``bool`` boolean cells, ``None`` empty cells, dates/times and
    everything else text.  The first row is styled as a header, frozen,
    and given an auto-filter.  Invalid sheet-name characters are
    replaced and the name is truncated to Excel's 31-char limit.

``make_pptx(title, slides)``
    ``slides`` is a list of ``(slide_title, bullets)`` where ``bullets``
    is a list of strings (or one string, split on newlines).  A title
    slide is generated from ``title`` (skipped if empty), followed by
    one 16:9 content slide per entry.

All XML is escaped and stripped of characters that are illegal in
XML 1.0, so arbitrary user text (including ``<``, ``&`` and Arabic)
round-trips safely.
"""

from __future__ import annotations

import datetime
import io
import math
import re
import zipfile
from decimal import Decimal
from xml.sax.saxutils import escape, quoteattr

__all__ = ["make_docx", "make_xlsx", "make_pptx"]

_XML_DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_CORE_REL = ("http://schemas.openxmlformats.org/package/2006/relationships/"
             "metadata/core-properties")
_ILLEGAL_XML = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufffe\uffff]")
_ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


def _clean(value) -> str:
    return _ILLEGAL_XML.sub("", "" if value is None else str(value))


def _esc(value) -> str:
    return escape(_clean(value))


def _is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text))


def _zip(parts: list[tuple[str, str]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, xml in parts:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, xml.encode("utf-8"))
    return buf.getvalue()


def _content_types(overrides: list[tuple[str, str]]) -> str:
    body = "".join(
        f'<Override PartName={quoteattr("/" + name)} '
        f'ContentType={quoteattr(ct)}/>' for name, ct in overrides)
    return (_XML_DECL + f'<Types xmlns="{_CT_NS}">'
            '<Default Extension="rels" ContentType="application/vnd.'
            'openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + body + "</Types>")


def _rels(rels: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<Relationship Id={quoteattr(rid)} Type={quoteattr(rtype)} '
        f'Target={quoteattr(target)}/>' for rid, rtype, target in rels)
    return _XML_DECL + f'<Relationships xmlns="{_REL_NS}">{body}</Relationships>'


def _core_props(title: str) -> str:
    now = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    return (_XML_DECL
            + '<cp:coreProperties '
            'xmlns:cp="http://schemas.openxmlformats.org/package/2006/'
            'metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{_esc(title)}</dc:title>"
            "<dc:creator>SuperAI</dc:creator>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
            "</cp:coreProperties>")


_CORE_CT = ("docProps/core.xml",
            "application/vnd.openxmlformats-package.core-properties+xml")


# ------------------------------------------------------------------ docx

def _docx_paragraph(text: str, style: str | None = None) -> str:
    arabic = _is_arabic(text)
    ppr = ""
    if style or arabic:
        inner = ""
        if style:
            inner += f'<w:pStyle w:val="{style}"/>'
        if arabic:
            inner += '<w:bidi/><w:jc w:val="right"/>'
        ppr = f"<w:pPr>{inner}</w:pPr>"
    rpr = ('<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" '
           'w:cs="Arial"/>'
           + ('<w:rtl/>' if arabic else "")
           + f'<w:lang w:val="{"ar-SA" if arabic else "en-US"}"/></w:rPr>')
    runs = ""
    for i, line in enumerate(text.split("\n")):
        if i:
            runs += "<w:r><w:br/></w:r>"
        if line:
            runs += (f'<w:r>{rpr}<w:t xml:space="preserve">'
                     f"{_esc(line)}</w:t></w:r>")
    return f"<w:p>{ppr}{runs}</w:p>"


def make_docx(title: str, paragraphs) -> bytes:
    if isinstance(paragraphs, str):
        paragraphs = [p for p in re.split(r"\n\s*\n", paragraphs) if p.strip()]
    body = ""
    if title:
        body += _docx_paragraph(str(title), "Title")
    for para in paragraphs or []:
        text = _clean(para)
        if text.startswith("## "):
            body += _docx_paragraph(text[3:], "Heading2")
        elif text.startswith("# "):
            body += _docx_paragraph(text[2:], "Heading1")
        else:
            body += _docx_paragraph(text)
    document = (
        _XML_DECL +
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main" '
        f'xmlns:r="{_R_NS}"><w:body>{body}'
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
        'w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
        "</w:sectPr></w:body></w:document>")
    styles = (
        _XML_DECL +
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main">'
        "<w:docDefaults><w:rPrDefault><w:rPr>"
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Arial"/>'
        '<w:sz w:val="22"/><w:szCs w:val="22"/>'
        "</w:rPr></w:rPrDefault></w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        "<w:name w:val=\"Normal\"/></w:style>"
        '<w:style w:type="paragraph" w:styleId="Title">'
        '<w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:rPr>'
        '<w:b/><w:color w:val="1F4E79"/><w:sz w:val="52"/>'
        '<w:szCs w:val="52"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:rPr>'
        '<w:b/><w:color w:val="1F4E79"/><w:sz w:val="36"/>'
        '<w:szCs w:val="36"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:rPr>'
        '<w:b/><w:color w:val="2E75B6"/><w:sz w:val="28"/>'
        '<w:szCs w:val="28"/></w:rPr></w:style>'
        "</w:styles>")
    return _zip([
        ("[Content_Types].xml", _content_types([
            ("word/document.xml",
             "application/vnd.openxmlformats-officedocument."
             "wordprocessingml.document.main+xml"),
            ("word/styles.xml",
             "application/vnd.openxmlformats-officedocument."
             "wordprocessingml.styles+xml"),
            _CORE_CT])),
        ("_rels/.rels", _rels([
            ("rId1", f"{_R_NS}/officeDocument", "word/document.xml"),
            ("rId2", _CORE_REL, "docProps/core.xml")])),
        ("word/document.xml", document),
        ("word/_rels/document.xml.rels", _rels([
            ("rId1", f"{_R_NS}/styles", "styles.xml")])),
        ("word/styles.xml", styles),
        ("docProps/core.xml", _core_props(title or "")),
    ])


# ------------------------------------------------------------------ xlsx

def _col_letter(index: int) -> str:  # 0-based
    letters = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _xlsx_cell(ref: str, value, header: bool) -> str:
    style = ' s="1"' if header else ""
    if value is None or value == "":
        return f'<c r="{ref}"{style}/>' if header else ""
    if isinstance(value, bool):
        return f'<c r="{ref}"{style} t="b"><v>{1 if value else 0}</v></c>'
    if isinstance(value, (int, float, Decimal)) \
            and not (isinstance(value, float) and not math.isfinite(value)):
        return f'<c r="{ref}"{style}><v>{value}</v></c>'
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        value = value.isoformat()
    return (f'<c r="{ref}"{style} t="inlineStr"><is>'
            f'<t xml:space="preserve">{_esc(value)}</t></is></c>')


def make_xlsx(rows, sheet_name: str = "Sheet1") -> bytes:
    rows = list(rows or [])
    if rows and all(isinstance(r, dict) for r in rows):
        headers: list = []
        for r in rows:
            for key in r:
                if key not in headers:
                    headers.append(key)
        rows = [headers] + [[r.get(h) for h in headers] for r in rows]
    norm: list[list] = []
    for r in rows:
        if isinstance(r, (str, bytes)) or not hasattr(r, "__iter__"):
            norm.append([r])
        else:
            norm.append(list(r))
    ncols = max((len(r) for r in norm), default=0)
    name = re.sub(r"[\[\]:*?/\\]", "-", _clean(sheet_name)).strip()[:31] \
        or "Sheet1"

    widths = []
    for c in range(ncols):
        longest = max((len(_clean(r[c])) if c < len(r) else 0) for r in norm)
        widths.append(min(42, max(10, longest + 2)))
    cols_xml = ""
    if widths:
        cols_xml = "<cols>" + "".join(
            f'<col min="{i + 1}" max="{i + 1}" width="{w}" '
            'customWidth="1"/>' for i, w in enumerate(widths)) + "</cols>"

    rows_xml = ""
    for ri, row in enumerate(norm, start=1):
        cells = "".join(
            _xlsx_cell(f"{_col_letter(ci)}{ri}",
                       row[ci] if ci < len(row) else None, ri == 1)
            for ci in range(ncols))
        rows_xml += f'<row r="{ri}">{cells}</row>'
    dimension = f"A1:{_col_letter(max(ncols - 1, 0))}{max(len(norm), 1)}"
    freeze = ""
    if len(norm) > 1:
        freeze = ('<sheetViews><sheetView workbookViewId="0">'
                  '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
                  'state="frozen"/><selection pane="bottomLeft" '
                  'activeCell="A2" sqref="A2"/></sheetView></sheetViews>')
    autofilter = ""
    if len(norm) > 1 and ncols:
        autofilter = f'<autoFilter ref="{dimension}"/>'
    sheet = (
        _XML_DECL +
        '<worksheet xmlns="http://schemas.openxmlformats.org/'
        f'spreadsheetml/2006/main" xmlns:r="{_R_NS}">'
        f'<dimension ref="{dimension}"/>{freeze}'
        "<sheetFormatPr defaultRowHeight=\"15\"/>"
        f"{cols_xml}<sheetData>{rows_xml}</sheetData>{autofilter}"
        "</worksheet>")
    workbook = (
        _XML_DECL +
        '<workbook xmlns="http://schemas.openxmlformats.org/'
        f'spreadsheetml/2006/main" xmlns:r="{_R_NS}"><sheets>'
        f'<sheet name={quoteattr(name)} sheetId="1" r:id="rId1"/>'
        "</sheets></workbook>")
    styles = (
        _XML_DECL +
        '<styleSheet xmlns="http://schemas.openxmlformats.org/'
        'spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/>'
        '<name val="Calibri"/></font></fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid">'
        '<fgColor rgb="FF1F4E79"/><bgColor rgb="FF1F4E79"/>'
        "</patternFill></fill></fills>"
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" '
        'borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" '
        'applyFont="1" applyFill="1" applyAlignment="1">'
        '<alignment horizontal="center" vertical="center" wrapText="1"/>'
        "</xf></cellXfs>"
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" '
        'builtinId="0"/></cellStyles></styleSheet>')
    return _zip([
        ("[Content_Types].xml", _content_types([
            ("xl/workbook.xml",
             "application/vnd.openxmlformats-officedocument."
             "spreadsheetml.sheet.main+xml"),
            ("xl/worksheets/sheet1.xml",
             "application/vnd.openxmlformats-officedocument."
             "spreadsheetml.worksheet+xml"),
            ("xl/styles.xml",
             "application/vnd.openxmlformats-officedocument."
             "spreadsheetml.styles+xml"),
            _CORE_CT])),
        ("_rels/.rels", _rels([
            ("rId1", f"{_R_NS}/officeDocument", "xl/workbook.xml"),
            ("rId2", _CORE_REL, "docProps/core.xml")])),
        ("xl/workbook.xml", workbook),
        ("xl/_rels/workbook.xml.rels", _rels([
            ("rId1", f"{_R_NS}/worksheet", "worksheets/sheet1.xml"),
            ("rId2", f"{_R_NS}/styles", "styles.xml")])),
        ("xl/worksheets/sheet1.xml", sheet),
        ("xl/styles.xml", styles),
        ("docProps/core.xml", _core_props(name)),
    ])


# ------------------------------------------------------------------ pptx

_EMU = 914400  # per inch
_SLIDE_W, _SLIDE_H = 12192000, 6858000  # 13.333 x 7.5 in (16:9)


def _pptx_paragraph(text: str, size: int, bold: bool = False,
                    color: str = "262626", align: str = "l",
                    space_after: int = 600) -> str:
    arabic = _is_arabic(text)
    if arabic and align == "l":
        align = "r"
    rtl = ' rtl="1"' if arabic else ""
    return (
        f'<a:p><a:pPr algn="{align}"{rtl} spcAft="{space_after}">'
        "<a:buNone/></a:pPr>"
        f'<a:r><a:rPr lang="{"ar-SA" if arabic else "en-US"}" '
        f'sz="{size}" b="{1 if bold else 0}" dirty="0">'
        f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        '<a:latin typeface="Calibri"/><a:cs typeface="Arial"/></a:rPr>'
        f"<a:t>{_esc(text)}</a:t></a:r>"
        f'<a:endParaRPr lang="en-US" sz="{size}"/></a:p>')


def _pptx_textbox(shape_id: int, name: str, x: float, y: float,
                  w: float, h: float, paragraphs: str,
                  anchor: str = "t") -> str:
    return (
        "<p:sp><p:nvSpPr>"
        f'<p:cNvPr id="{shape_id}" name={quoteattr(name)}/>'
        '<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>'
        f'<a:xfrm><a:off x="{int(x * _EMU)}" y="{int(y * _EMU)}"/>'
        f'<a:ext cx="{int(w * _EMU)}" cy="{int(h * _EMU)}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/>'
        "<a:ln><a:noFill/></a:ln></p:spPr>"
        f'<p:txBody><a:bodyPr wrap="square" anchor="{anchor}">'
        "<a:normAutofit/></a:bodyPr><a:lstStyle/>"
        f"{paragraphs}</p:txBody></p:sp>")


def _pptx_rect(shape_id: int, x: float, y: float, w: float, h: float,
               color: str) -> str:
    return (
        "<p:sp><p:nvSpPr>"
        f'<p:cNvPr id="{shape_id}" name="Rectangle {shape_id}"/>'
        "<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>"
        f'<a:xfrm><a:off x="{int(x * _EMU)}" y="{int(y * _EMU)}"/>'
        f'<a:ext cx="{int(w * _EMU)}" cy="{int(h * _EMU)}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        "<a:ln><a:noFill/></a:ln></p:spPr>"
        "<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>")


def _pptx_slide(shapes: str, bg: str = "FFFFFF") -> str:
    return (
        _XML_DECL +
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/'
        '2006/main" '
        f'xmlns:r="{_R_NS}" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/'
        '2006/main"><p:cSld>'
        f'<p:bg><p:bgPr><a:solidFill><a:srgbClr val="{bg}"/>'
        "</a:solidFill><a:effectLst/></p:bgPr></p:bg>"
        "<p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/>"
        "<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr>"
        '<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm>'
        f"</p:grpSpPr>{shapes}</p:spTree></p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>")


def _pptx_theme() -> str:
    def srgb(tag, val):
        return f'<a:{tag}><a:srgbClr val="{val}"/></a:{tag}>'
    clr = (
        '<a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1>'
        '<a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>'
        + srgb("dk2", "44546A") + srgb("lt2", "E7E6E6")
        + srgb("accent1", "4472C4") + srgb("accent2", "ED7D31")
        + srgb("accent3", "A5A5A5") + srgb("accent4", "FFC000")
        + srgb("accent5", "5B9BD5") + srgb("accent6", "70AD47")
        + srgb("hlink", "0563C1") + srgb("folHlink", "954F72"))
    solid = ('<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>')
    line = ('<a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/>'
            "</a:solidFill></a:ln>")
    return (
        _XML_DECL +
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/'
        '2006/main" name="Office Theme"><a:themeElements>'
        f'<a:clrScheme name="Office">{clr}</a:clrScheme>'
        '<a:fontScheme name="Office"><a:majorFont>'
        '<a:latin typeface="Calibri Light"/><a:ea typeface=""/>'
        '<a:cs typeface=""/></a:majorFont><a:minorFont>'
        '<a:latin typeface="Calibri"/><a:ea typeface=""/>'
        '<a:cs typeface=""/></a:minorFont></a:fontScheme>'
        '<a:fmtScheme name="Office">'
        f"<a:fillStyleLst>{solid * 3}</a:fillStyleLst>"
        f"<a:lnStyleLst>{line * 3}</a:lnStyleLst>"
        "<a:effectStyleLst>"
        + "<a:effectStyle><a:effectLst/></a:effectStyle>" * 3
        + "</a:effectStyleLst>"
        f"<a:bgFillStyleLst>{solid * 3}</a:bgFillStyleLst>"
        "</a:fmtScheme></a:themeElements></a:theme>")


def make_pptx(title: str, slides) -> bytes:
    slide_xmls: list[str] = []
    if title:
        shapes = _pptx_textbox(
            2, "Title", 0.8, 2.4, 11.73, 2.0,
            _pptx_paragraph(str(title), 4400, bold=True, color="FFFFFF",
                            align="ctr"),
            anchor="ctr")
        slide_xmls.append(_pptx_slide(shapes, bg="1F4E79"))
    for slide_title, bullets in slides or []:
        if isinstance(bullets, str):
            bullets = [b for b in bullets.splitlines() if b.strip()]
        paras = "".join(
            _pptx_paragraph("•  " + re.sub(r"^[-•]\s*", "", _clean(b)),
                            2000, space_after=900)
            for b in (bullets or []))
        if not paras:
            paras = _pptx_paragraph("", 2000)
        shapes = (
            _pptx_rect(2, 0, 0, 13.333, 1.15, "1F4E79")
            + _pptx_textbox(3, "Slide Title", 0.6, 0.18, 12.13, 0.85,
                            _pptx_paragraph(str(slide_title), 3000,
                                            bold=True, color="FFFFFF"),
                            anchor="ctr")
            + _pptx_textbox(4, "Bullets", 0.7, 1.55, 11.93, 5.5, paras))
        slide_xmls.append(_pptx_slide(shapes))
    if not slide_xmls:
        slide_xmls.append(_pptx_slide(_pptx_textbox(
            2, "Title", 0.8, 2.4, 11.73, 2.0,
            _pptx_paragraph("", 4400, align="ctr"), anchor="ctr"),
            bg="1F4E79"))

    n = len(slide_xmls)
    sld_ids = "".join(
        f'<p:sldId id="{256 + i}" r:id="rId{i + 2}"/>' for i in range(n))
    presentation = (
        _XML_DECL +
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/'
        'drawingml/2006/main" '
        f'xmlns:r="{_R_NS}" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/'
        '2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/>'
        "</p:sldMasterIdLst>"
        f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
        f'<p:sldSz cx="{_SLIDE_W}" cy="{_SLIDE_H}" type="screen16x9"/>'
        '<p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
    master = (
        _XML_DECL +
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/'
        'drawingml/2006/main" '
        f'xmlns:r="{_R_NS}" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/'
        '2006/main"><p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/>'
        "</p:nvGrpSpPr><p:grpSpPr>"
        '<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm>'
        "</p:grpSpPr></p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" '
        'accent1="accent1" accent2="accent2" accent3="accent3" '
        'accent4="accent4" accent5="accent5" accent6="accent6" '
        'hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/>'
        "</p:sldLayoutIdLst></p:sldMaster>")
    layout = (
        _XML_DECL +
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/'
        'drawingml/2006/main" '
        f'xmlns:r="{_R_NS}" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/'
        '2006/main" type="blank" preserve="1">'
        '<p:cSld name="Blank"><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/>'
        "</p:nvGrpSpPr><p:grpSpPr>"
        '<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm>'
        "</p:grpSpPr></p:spTree></p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>")

    pres_rels = [("rId1", f"{_R_NS}/slideMaster",
                  "slideMasters/slideMaster1.xml")]
    pres_rels += [(f"rId{i + 2}", f"{_R_NS}/slide",
                   f"slides/slide{i + 1}.xml") for i in range(n)]
    overrides = [
        ("ppt/presentation.xml",
         "application/vnd.openxmlformats-officedocument.presentationml."
         "presentation.main+xml"),
        ("ppt/slideMasters/slideMaster1.xml",
         "application/vnd.openxmlformats-officedocument.presentationml."
         "slideMaster+xml"),
        ("ppt/slideLayouts/slideLayout1.xml",
         "application/vnd.openxmlformats-officedocument.presentationml."
         "slideLayout+xml"),
        ("ppt/theme/theme1.xml",
         "application/vnd.openxmlformats-officedocument.theme+xml"),
        _CORE_CT,
    ] + [(f"ppt/slides/slide{i + 1}.xml",
          "application/vnd.openxmlformats-officedocument.presentationml."
          "slide+xml") for i in range(n)]

    parts = [
        ("[Content_Types].xml", _content_types(overrides)),
        ("_rels/.rels", _rels([
            ("rId1", f"{_R_NS}/officeDocument", "ppt/presentation.xml"),
            ("rId2", _CORE_REL, "docProps/core.xml")])),
        ("ppt/presentation.xml", presentation),
        ("ppt/_rels/presentation.xml.rels", _rels(pres_rels)),
        ("ppt/slideMasters/slideMaster1.xml", master),
        ("ppt/slideMasters/_rels/slideMaster1.xml.rels", _rels([
            ("rId1", f"{_R_NS}/slideLayout",
             "../slideLayouts/slideLayout1.xml"),
            ("rId2", f"{_R_NS}/theme", "../theme/theme1.xml")])),
        ("ppt/slideLayouts/slideLayout1.xml", layout),
        ("ppt/slideLayouts/_rels/slideLayout1.xml.rels", _rels([
            ("rId1", f"{_R_NS}/slideMaster",
             "../slideMasters/slideMaster1.xml")])),
        ("ppt/theme/theme1.xml", _pptx_theme()),
        ("docProps/core.xml", _core_props(title or "")),
    ]
    for i, xml in enumerate(slide_xmls, start=1):
        parts.append((f"ppt/slides/slide{i}.xml", xml))
        parts.append((f"ppt/slides/_rels/slide{i}.xml.rels", _rels([
            ("rId1", f"{_R_NS}/slideLayout",
             "../slideLayouts/slideLayout1.xml")])))
    return _zip(parts)
