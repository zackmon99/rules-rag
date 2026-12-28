"""Turn a rulebook PDF into passages that keep their headings and page numbers.

Nothing here knows about a particular game. Headings are found from the fonts,
and the reading order from where the text sits on the page.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import pymupdf

READER_VERSION = 2  # raise when books already in a library should be read again
MIN_FONT = 5  # smaller text is a printer's mark or a hidden watermark
MAX_CHARS = 2200  # a passage this size holds a stat block or a full rule
OVERLAP_CHARS = 250
LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "\u00ad": "-", "\u00a0": " "}
)


class PdfError(Exception):
    """The PDF can't be used, with a message meant for the person."""


@dataclass
class Line:
    text: str
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold: bool
    small: float = 0  # the smallest text in the row, where cells were joined
    level: int = 0  # 0 is body text, 1 the largest heading


@dataclass
class Section:
    title: str
    level: int
    page: int
    lines: list[Line] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)


@dataclass
class Passage:
    title: str
    path: str  # "Combat > Conditions > Grappled"
    titles: list[str]  # every heading inside the passage
    text: str
    page_start: int  # 0-based index in the PDF
    page_end: int


@dataclass
class Book:
    passages: list[Passage]
    pages: int
    page_offset: int  # printed page number minus PDF index
    empty_pages: int


def read_book(path: str | Path) -> Book:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise PdfError(f"{Path(path).name} could not be opened as a PDF ({exc}).") from exc
    with doc:
        if not doc.is_pdf:
            raise PdfError(f"{Path(path).name} is not a PDF.")
        if doc.needs_pass:
            raise PdfError(f"{Path(path).name} is password protected. Remove the password first.")
        pages = [_page_lines(page) for page in doc]
        heights = [page.rect.height for page in doc]

    empty = sum(1 for lines in pages if sum(len(l.text) for l in lines) < 20)
    if not pages or empty > len(pages) * 0.6:
        raise PdfError(
            f"{Path(path).name} has almost no readable text, so it is probably a scan. "
            "Run it through OCR first, for example: ocrmypdf input.pdf output.pdf"
        )

    offset = _printed_offset(pages, heights)
    pages = _drop_running_text(pages, heights)
    # Books keep one column layout, so a page that is hard to read alone (half
    # text, half table) can borrow the gutter that most other pages have.
    gutters = Counter(round(g / 4) * 4 for page in pages if (g := _find_gutter(page)))
    usual, votes = gutters.most_common(1)[0] if gutters else (None, 0)
    usual = usual if votes >= 5 else None
    lines = [line for page in pages for line in _merge_rows(_reading_order(page, usual))]
    lines = _attach_drop_caps(lines)
    lines = [l for l in lines if not re.search(r"(\.\s?){4,}\s*\d+\s*$", l.text)]  # contents page
    _mark_headings(lines)
    vocabulary = {w.lower() for l in lines for w in re.findall(r"[^\W\d_]+", l.text)}
    passages: list[Passage] = []
    for section in _sections(lines):
        passages += _passages(section, [], vocabulary)
    return Book(passages, len(pages), offset, empty)


# --- reading the page ------------------------------------------------------


def _page_lines(page: pymupdf.Page) -> list[Line]:
    out = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for raw in block.get("lines", []):
            if abs(raw["dir"][1]) > 0.1:  # sideways margin text
                continue
            spans = [s for s in raw["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in raw["spans"]).translate(LIGATURES)
            text = re.sub(r"\s+", " ", text).strip()
            chars = sum(len(s["text"]) for s in spans)
            bold = sum(len(s["text"]) for s in spans if _is_bold(s))
            size = max(spans, key=lambda s: len(s["text"]))["size"]
            if size < MIN_FONT:
                continue
            x0 = min(s["bbox"][0] for s in spans)
            x1 = max(s["bbox"][2] for s in spans)
            _, y0, _, y1 = raw["bbox"]
            out.append(Line(text, page.number, x0, y0, x1, y1, size, bold > chars * 0.9, size))
    # Some PDFs draw the same text twice in one place.
    return list({(l.text, round(l.x0), round(l.y0)): l for l in out}.values())


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or bool(
        re.search(r"bold|black|heavy|semibold", span["font"], re.I)
    )


def _in_margin(line: Line, height: float) -> bool:
    return line.y1 < height * 0.08 or line.y0 > height * 0.92


def _printed_offset(pages: list[list[Line]], heights: list[float]) -> int:
    """Work out the printed page numbers, which rarely match the PDF's own."""
    offsets: Counter[int] = Counter()
    for i, lines in enumerate(pages):
        found = set()
        for line in lines:
            if _in_margin(line, heights[i]):
                if m := re.search(r"^(\d{1,4})\b|\b(\d{1,4})$", line.text):
                    found.add(int(m[1] or m[2]) - i)
        offsets.update(found)
    if offsets:
        offset, votes = offsets.most_common(1)[0]
        if votes >= max(2, len(pages) * 0.3):
            return offset
    return 1


def _drop_running_text(pages: list[list[Line]], heights: list[float]) -> list[list[Line]]:
    """Remove page numbers, repeating headers and footers, and chapter tabs."""
    key = lambda l: re.sub(r"\d+", "#", l.text.lower())
    # A tab down the side of the page sits in the same spot throughout a chapter.
    spot = lambda l: (l.text, round(l.x0 / 3), round(l.y0 / 3))
    spots = Counter(s for lines in pages for s in {spot(l) for l in lines})
    seen: Counter[str] = Counter()
    for i, lines in enumerate(pages):
        seen.update({key(l) for l in lines if _in_margin(l, heights[i])})
    return [
        [
            l
            for l in lines
            if spots[spot(l)] < 5
            and not (_in_margin(l, heights[i]) and (seen[key(l)] >= 3 or key(l).strip() == "#"))
        ]
        for i, lines in enumerate(pages)
    ]


def _reading_order(lines: list[Line], usual: float | None = None) -> list[list[Line]]:
    """Group lines into columns, in the order a person would read them.

    Looks for a vertical gutter that few lines cross. Lines that do cross it
    (chapter titles, wide tables) split the page into bands.
    """
    by_y = sorted(lines, key=lambda l: (l.y0, l.x0))
    gutter = _find_gutter(lines)
    if gutter is None and usual is not None and _is_half_prose(lines, usual):
        gutter = usual
    if gutter is None:
        return [by_y] if by_y else []
    groups: list[list[Line]] = []
    left: list[Line] = []
    right: list[Line] = []

    def flush():
        for side in (left, right):
            groups.extend(_reading_order(list(side)))
            side.clear()

    wide: list[Line] = []
    for line in by_y:
        if line.x0 < gutter < line.x1:
            flush()
            wide.append(line)
            continue
        if wide:
            groups.append(list(wide))
            wide.clear()
        (left if line.x1 <= gutter else right).append(line)
    flush()
    if wide:
        groups.append(wide)
    return groups


def _find_gutter(lines: list[Line]) -> float | None:
    if len(lines) < 8:
        return None
    x0, x1 = min(l.x0 for l in lines), max(l.x1 for l in lines)
    best, best_crossing = None, len(lines) * 0.3
    for step in range(25, 76):
        x = x0 + (x1 - x0) * step / 100
        left = [l for l in lines if l.x1 <= x]
        right = [l for l in lines if l.x0 >= x]
        crossing = len(lines) - len(left) - len(right)
        if len(left) < 4 or len(right) < 4 or crossing >= best_crossing:
            continue
        # Prose fills its column. Table cells don't, and a table must be read
        # across, not down.
        if median(l.x1 - l.x0 for l in left) < (x - x0) * 0.5:
            continue
        if median(l.x1 - l.x0 for l in right) < (x1 - x) * 0.45:
            continue
        best, best_crossing = x, crossing
    return best


def _is_half_prose(lines: list[Line], gutter: float) -> bool:
    """Whether either side of the gutter holds full lines of text."""
    sides = [l for l in lines if l.x1 <= gutter], [l for l in lines if l.x0 >= gutter]
    if sum(map(len, sides)) < len(lines) * 0.8:
        return False
    for side in sides:
        if len(side) >= 8:
            width = max(l.x1 for l in side) - min(l.x0 for l in side)
            full = [l for l in side if l.x1 - l.x0 > width * 0.85]
            if len(full) >= max(6, len(side) * 0.3):
                return True
    return False


def _merge_rows(groups: list[list[Line]]) -> list[Line]:
    """Join the cells of a table row, which the PDF stores separately."""
    out: list[Line] = []
    for group in groups:
        rows: list[list[Line]] = []
        for line in group:
            middle = (line.y0 + line.y1) / 2
            if rows:
                last = rows[-1][-1]
                if abs(middle - (last.y0 + last.y1) / 2) < 3 and not (
                    line.x0 < last.x1 - 2 and line.x1 > last.x0 + 2
                ):
                    rows[-1].append(line)
                    continue
            rows.append([line])
        for row in rows:
            row.sort(key=lambda l: l.x0)
            text = row[0].text
            for a, b in zip(row, row[1:]):
                text += (" | " if b.x0 - a.x1 > a.size * 0.8 else " ") + b.text
            main = max(row, key=lambda l: len(l.text))
            out.append(
                Line(
                    text, row[0].page, row[0].x0, min(l.y0 for l in row), row[-1].x1,
                    max(l.y1 for l in row), main.size, all(l.bold for l in row),
                    min(l.size for l in row),
                )
            )
    return out


def _attach_drop_caps(lines: list[Line]) -> list[Line]:
    out: list[Line] = []
    cap = ""
    for line in lines:
        if len(line.text) == 1 and line.text.isalpha() and line.size > 20:
            cap = line.text
            continue
        if cap:
            line.text, cap = cap + line.text, ""
        out.append(line)
    return out


# --- finding the structure -------------------------------------------------


def _mark_headings(lines: list[Line]) -> None:
    weights: Counter[float] = Counter()
    for l in lines:
        weights[round(l.size * 2) / 2] += len(l.text)
    body = weights.most_common(1)[0][0]

    def looks_like_title(l: Line) -> bool:
        return (
            len(l.text) <= 80
            # "FIREBALL | SPELL 3" is a heading, a row of a table isn't.
            and (l.text.count(" | ") <= 1 and l.small >= body * 1.12 or " | " not in l.text)
            and sum(c.isalpha() for c in l.text) >= 3
            and not l.text.endswith((".", ",", ";", ":"))
        )

    big = [l for l in lines if l.size >= body * 1.12 and looks_like_title(l)]
    sizes = sorted({round(l.size) for l in big}, reverse=True)
    for l in big:
        l.level = sizes.index(round(l.size)) + 1
    for i, l in enumerate(lines):
        if l.level or not l.bold or l.size < body * 0.95 or not looks_like_title(l):
            continue
        # A bold line is a heading when ordinary text follows it. In a table
        # header or a run of bold text it is not.
        after = lines[i + 1] if i + 1 < len(lines) else None
        if len(l.text) <= 60 and l.text[0].isupper() and after and " | " not in after.text:
            l.level = len(sizes) + 1


def _sections(lines: list[Line]) -> list[Section]:
    root = Section("", 0, 0)
    stack = [root]
    previous: Line | None = None
    for line in lines:
        if line.level:
            current = stack[-1]
            if (
                previous is not None
                and previous.level == line.level
                and previous.page == line.page
                and not current.lines
                and 0 <= line.y0 - previous.y1 < line.size * 0.5
                and abs(line.x0 - previous.x0) < line.size * 6
                and len(current.title) + len(line.text) < 90
                and (line.text[0].islower() or re.search(r"(\b(of|the|and|for|to|with|a|in)|[&,\-])$", current.title, re.I))
            ):
                current.title += " " + line.text  # a heading that wrapped
            else:
                while stack[-1].level >= line.level:
                    stack.pop()
                section = Section(line.text, line.level, line.page)
                stack[-1].children.append(section)
                stack.append(section)
        else:
            stack[-1].lines.append(line)
        previous = line
    return ([Section("", 0, root.lines[0].page, root.lines)] if root.lines else []) + root.children


# --- building passages -----------------------------------------------------


def _size(section: Section) -> int:
    return sum(len(l.text) + 1 for l in section.lines) + sum(
        len(c.title) + 2 + _size(c) for c in section.children
    )


def _flatten(section: Section) -> list[tuple[Line | None, Section]]:
    out: list[tuple[Line | None, Section]] = [(l, section) for l in section.lines]
    for child in section.children:
        out.append((None, child))
        out += _flatten(child)
    return out


def _passages(section: Section, parents: list[str], vocabulary: set[str]) -> list[Passage]:
    path = [p for p in [*parents, section.title] if p]
    if _size(section) <= MAX_CHARS:
        # Small enough to keep whole, so a stat block stays with its actions.
        items = _flatten(section)
        if not any(line for line, _ in items):
            return []
        text = _join(items, vocabulary)
        titles = [section.title, *(s.title for line, s in items if line is None)]
        pages = [line.page if line else s.page for line, s in items]
        return [_passage(path, titles, text, min(section.page, *pages), max(pages))]

    out = []
    start: list[Line] = []
    size = 0
    fresh = 0  # lines not already in the passage before
    for line in section.lines:
        if fresh and size + len(line.text) > MAX_CHARS:
            out.append(_from_lines(path, section, start, vocabulary))
            tail, kept = [], 0
            for l in reversed(start):
                if kept + len(l.text) > OVERLAP_CHARS:
                    break
                tail.insert(0, l)
                kept += len(l.text)
            start, size, fresh = tail, kept, 0
        start.append(line)
        size += len(line.text)
        fresh += 1
    if fresh:
        out.append(_from_lines(path, section, start, vocabulary))
    for child in section.children:
        out += _passages(child, path, vocabulary)
    return out


def _from_lines(path, section, lines, vocabulary) -> Passage:
    text = _join([(l, section) for l in lines], vocabulary)
    return _passage(path, [section.title], text, lines[0].page, lines[-1].page)


def _passage(path, titles, text, first, last) -> Passage:
    return Passage(
        title=path[-1] if path else "",
        path=" > ".join(path),
        titles=[t for t in titles if t],
        text=text,
        page_start=first,
        page_end=last,
    )


def _join(items: list[tuple[Line | None, Section]], vocabulary: set[str]) -> str:
    text = ""
    previous: Line | None = None
    for line, section in items:
        if line is None:
            text += f"\n\n{section.title}\n"
            previous = None
            continue
        if previous is None:
            text += line.text
        elif text.endswith("-") and line.text[0].islower():
            # Rejoin a word split across lines, but keep a real hyphen.
            first = re.search(r"([^\W\d_]+)-$", text)
            second = re.match(r"[^\W\d_]+", line.text)
            whole = (first[1] + second[0]).lower() if first and second else ""
            text = (text[:-1] if whole in vocabulary else text) + line.text
        else:
            new_paragraph = (
                line.page == previous.page and line.y0 - previous.y1 > line.size * 0.45
            )
            if " | " in line.text or " | " in previous.text:
                text += "\n"
            else:
                text += "\n\n" if new_paragraph else "\n" if line.bold else " "
            text += line.text
        previous = line
    return text.strip()
