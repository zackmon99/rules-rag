import pymupdf
import pytest
from sample_books import FILLER, _write

from rules_rag.pdf import PdfError, read_book


def find(book, title):
    return next(p for p in book.passages if title in p.titles)


def test_columns_are_read_down_and_tables_across(pdfs):
    text = find(read_book(pdfs["players"]), "Your Turn").text
    assert "Heavy Strike | 2 | Attack for double damage dice" in text
    assert text.index("Making an Attack") < text.index("Flanking") < text.index("Reactions")


def test_stat_blocks_stay_whole_across_columns_and_pages(tmp_path):
    content = [("h1", "Bestiary")]
    for i in range(40):
        content += [
            ("h2", f"Beast Number{i}"), ("p", f"Defense {i} opening. " + FILLER),
            ("h3", "Actions"), ("p", f"Attack. The closing line of beast {i}."),
        ]
    book = read_book(_write(tmp_path / "b.pdf", content, 2, 9, "Bestiary of Many Beasts", 101))
    assert book.pages > 3
    assert book.page_offset == 101
    for i in range(40):
        text = find(book, f"Beast Number{i}").text
        assert f"Defense {i} opening." in text and f"closing line of beast {i}." in text
        assert "BESTIARY OF MANY" not in text


def test_bold_headings_the_size_of_the_text(pdfs):
    book = read_book(pdfs["guide"])
    assert find(book, "Deep Water").text.startswith("Creatures in deep water")
    assert "Falling" not in find(book, "Deep Water").titles


def test_printed_page_numbers(pdfs):
    assert read_book(pdfs["players"]).page_offset == 9


def test_long_sections_are_split_without_losing_text(tmp_path):
    rules = [f"Rule {i} says the answer is {i * 7}." for i in range(400)]
    book = read_book(
        _write(tmp_path / "l.pdf", [("h1", "Long"), ("p", " ".join(rules))], 2, 10, "Long", 1)
    )
    assert max(len(p.text) for p in book.passages) < 2600
    everything = " ".join(p.text for p in book.passages)
    assert all(rule in everything for rule in rules)


def test_scans_and_bad_files_are_explained(tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    doc.save(tmp_path / "scan.pdf")
    with pytest.raises(PdfError, match="OCR"):
        read_book(tmp_path / "scan.pdf")
    (tmp_path / "bad.pdf").write_text("not a pdf")
    with pytest.raises(PdfError, match="could not be opened|not a PDF"):
        read_book(tmp_path / "bad.pdf")


def test_side_tabs_and_hidden_marks_do_not_break_the_columns(tmp_path):
    """Published books print chapter tabs, and shops stamp tiny marks at the edges."""
    content = [("h1", "Actions")]
    for i in range(60):
        content += [("h2", f"POWER NUMBER{i} [two-actions]"), ("p", f"Start {i}. " + FILLER + f"End {i}.")]
    source = _write(tmp_path / "a.pdf", content, 2, 9, "Book", 1)
    doc = pymupdf.open(source)
    for page in doc:
        for mark in range(4):
            page.insert_text((1, 100 + mark * 150), "26377099", fontsize=1)
            page.insert_text((page.rect.width - 4, 100 + mark * 150), "734913", fontsize=1)
        for n, tab in enumerate(["Intro", "Classes", "Spells", "Flanking"]):
            page.insert_text((page.rect.width - 45, 200 + n * 40), tab, fontsize=9)
    doc.save(tmp_path / "b.pdf")
    book = read_book(tmp_path / "b.pdf")
    assert book.pages >= 5
    for i in range(60):
        text = find(book, f"POWER NUMBER{i} [two-actions]").text
        assert f"Start {i}." in text and f"End {i}." in text and " | " not in text
        assert "26377099" not in text and "Classes" not in text
