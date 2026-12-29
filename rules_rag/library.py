"""The library: games, their books, and the search index, in one SQLite file."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import home
from .pdf import READER_VERSION, Book, read_book

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    id INTEGER PRIMARY KEY,
    game TEXT NOT NULL COLLATE NOCASE,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,            -- core or supplement
    sha256 TEXT NOT NULL,
    file TEXT NOT NULL,
    pages INTEGER NOT NULL,
    page_offset INTEGER NOT NULL,
    UNIQUE (game, sha256)
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    path TEXT NOT NULL,
    text TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_book ON passages(book_id);
CREATE TABLE IF NOT EXISTS headings (
    name TEXT NOT NULL,            -- normalized heading text
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    main INTEGER NOT NULL          -- 1 when it is the passage's own title
);
CREATE INDEX IF NOT EXISTS headings_name ON headings(name);
CREATE INDEX IF NOT EXISTS headings_passage ON headings(passage_id);
CREATE TABLE IF NOT EXISTS vectors (
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (passage_id, model)
);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(
    title, path, text, tokenize = 'porter unicode61'
);
"""


@dataclass(frozen=True)
class BookInfo:
    id: int
    game: str
    title: str
    kind: str
    file: str
    pages: int
    page_offset: int
    passages: int


@dataclass(frozen=True)
class Hit:
    id: int
    book_id: int
    book: str
    kind: str
    title: str
    path: str
    text: str
    page_start: int  # 0-based index in the PDF
    page_end: int
    page_offset: int

    @property
    def pages(self) -> str:
        """The page as printed in the book, where that could be worked out."""
        first, last = self.page_start + self.page_offset, self.page_end + self.page_offset
        if first < 1:
            return f"PDF page {self.page_start + 1}"
        return f"p. {first}" if first == last else f"pp. {first}-{last}"


def normalize(name: str) -> str:
    """'Opportunity Attacks' and 'opportunity attack' become the same key."""
    name = re.sub(r"\[[^\]]*\]|\|.*", " ", name)  # "FIREBALL [two-actions] | SPELL 3"
    words = re.findall(r"[^\W_]+", name.lower().replace("’", "").replace("'", ""))
    return " ".join(w[:-1] if len(w) > 3 and w[-1] == "s" and w[-2] not in "su" else w for w in words)


def title_from_file(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", Path(name).stem).strip() or name


class Library:
    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder) if folder else home()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "library.db", check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        if not self.db.execute("SELECT 1 FROM books").fetchone():
            self.db.execute(f"PRAGMA user_version = {READER_VERSION}")

    @property
    def outdated(self) -> bool:
        """Whether the books were read by an older version that did it less well."""
        return self.db.execute("PRAGMA user_version").fetchone()[0] < READER_VERSION

    # --- books ---

    def add_book(
        self, path: str | Path, game: str, title: str | None = None, kind: str = "core"
    ) -> BookInfo:
        path, game = Path(path), game.strip()
        if not game:
            raise ValueError("Give the game a name.")
        if kind not in ("core", "supplement"):
            raise ValueError("A book is either core or supplement.")
        with open(path, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        for book in self.books(game):
            game = book.game  # keep the first spelling of the name
        if row := self.db.execute(
            "SELECT title FROM books WHERE game = ? AND sha256 = ?", (game, digest)
        ).fetchone():
            raise ValueError(f"{path.name} is already in {game} as “{row[0]}”.")

        book = read_book(path)
        # Keep a copy, so an answer can show the page it came from.
        stored = self.folder / "pdfs" / f"{digest}.pdf"
        stored.parent.mkdir(exist_ok=True)
        if not stored.exists():
            shutil.copyfile(path, stored)
        with self.db:
            book_id = self.db.execute(
                "INSERT INTO books (game, title, kind, sha256, file, pages, page_offset)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    game, title or title_from_file(path.name), kind, digest,
                    f"pdfs/{stored.name}", book.pages, book.page_offset,
                ),
            ).lastrowid
            self._store(book_id, book)
        return next(b for b in self.books(game) if b.id == book_id)

    def reread(self, progress: Callable[[str], None] = lambda title: None) -> None:
        """Read every stored PDF again. Embeddings must be made again after."""
        for info in self.books():
            progress(info.title)
            book = read_book(self.folder / info.file)
            with self.db:
                self._clear(info.id)
                self.db.execute(
                    "UPDATE books SET page_offset = ? WHERE id = ?", (book.page_offset, info.id)
                )
                self._store(info.id, book)
        self.db.execute(f"PRAGMA user_version = {READER_VERSION}")

    def _clear(self, book_id: int) -> None:
        self.db.execute(
            "DELETE FROM search WHERE rowid IN (SELECT id FROM passages WHERE book_id = ?)",
            (book_id,),
        )
        self.db.execute("DELETE FROM passages WHERE book_id = ?", (book_id,))

    def _store(self, book_id: int, book: Book) -> None:
        for p in book.passages:
            pid = self.db.execute(
                "INSERT INTO passages (book_id, title, path, text, page_start, page_end)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (book_id, p.title, p.path, p.text, p.page_start, p.page_end),
            ).lastrowid
            self.db.execute(
                "INSERT INTO search (rowid, title, path, text) VALUES (?, ?, ?, ?)",
                (pid, " ".join(p.titles), p.path, p.text),
            )
            names = {normalize(t): 0 for t in p.titles} | {normalize(p.title): 1}
            self.db.executemany(
                "INSERT INTO headings VALUES (?, ?, ?)",
                [(name, pid, main) for name, main in names.items() if name],
            )

    def remove_book(self, book_id: int) -> None:
        row = self.db.execute("SELECT file FROM books WHERE id = ?", (book_id,)).fetchone()
        if not row:
            raise ValueError(f"There is no book {book_id}.")
        with self.db:
            self._clear(book_id)
            self.db.execute("DELETE FROM books WHERE id = ?", (book_id,))
        if not self.db.execute("SELECT 1 FROM books WHERE file = ?", (row[0],)).fetchone():
            (self.folder / row[0]).unlink(missing_ok=True)

    def books(self, game: str | None = None) -> list[BookInfo]:
        where, args = ("WHERE b.game = ?", (game,)) if game else ("", ())
        rows = self.db.execute(
            "SELECT b.id, b.game, b.title, b.kind, b.file, b.pages, b.page_offset,"
            " (SELECT count(*) FROM passages p WHERE p.book_id = b.id)"
            f" FROM books b {where} ORDER BY b.game, b.kind, b.id",
            args,
        )
        return [BookInfo(*row) for row in rows]

    def games(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT game FROM books ORDER BY game")]

    def page_image(self, hit: Hit, page: int | None = None) -> bytes:
        import pymupdf

        file = self.db.execute("SELECT file FROM books WHERE id = ?", (hit.book_id,)).fetchone()[0]
        with pymupdf.open(self.folder / file) as doc:
            index = hit.page_start if page is None else page
            return doc[index].get_pixmap(dpi=110).tobytes("png")

    # --- lookups, each returning passage ids, best first ---

    def hits(self, ids: list[int]) -> list[Hit]:
        rows = self.db.execute(
            "SELECT p.id, b.id, b.title, b.kind, p.title, p.path, p.text, p.page_start,"
            " p.page_end, b.page_offset FROM passages p JOIN books b ON b.id = p.book_id"
            " WHERE p.id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        )
        found = {row[0]: Hit(*row) for row in rows}
        return [found[i] for i in ids if i in found]

    def by_heading(self, name: str, book_ids: list[int], limit: int = 6) -> list[int]:
        """Passages headed exactly by this name, core books first."""
        rows = self.db.execute(
            "SELECT h.passage_id FROM headings h JOIN passages p ON p.id = h.passage_id"
            " JOIN books b ON b.id = p.book_id"
            " WHERE h.name = ? AND b.id IN (SELECT value FROM json_each(?))"
            " ORDER BY h.main DESC, b.kind, p.id LIMIT ?",
            (normalize(name), json.dumps(book_ids), limit),
        )
        return [r[0] for r in rows]

    def section(self, book_id: int, path: str) -> list[int]:
        """Every passage under a heading, in the book's order."""
        rows = self.db.execute(
            "SELECT id FROM passages WHERE book_id = ?"
            " AND (path = ? OR substr(path, 1, ?) = ?) ORDER BY id",
            (book_id, path, len(path) + 3, f"{path} > "),
        )
        return [r[0] for r in rows]

    def defined_terms(self, book_ids: list[int]) -> dict[str, list[int]]:
        """Short entries from the books' own glossaries and lists of conditions."""
        rows = self.db.execute(
            "SELECT id, title, path FROM passages WHERE length(text) < 1500"
            " AND book_id IN (SELECT value FROM json_each(?)) ORDER BY id",
            (json.dumps(book_ids),),
        )
        terms: dict[str, list[int]] = {}
        for pid, title, path in rows:
            parents = path.rpartition(" > ")[0]
            if re.search(r"\b(conditions?|glossary|definitions?|key terms)\b", parents, re.I):
                if (name := normalize(title)) and len(name.split()) <= 3:
                    terms.setdefault(name, []).append(pid)
        return terms

    def by_words(self, query: str, book_ids: list[int], limit: int = 30) -> list[int]:
        words = [w for w in re.findall(r"[^\W_]+", query.lower()) if w not in STOPWORDS]
        if not words:
            return []
        rows = self.db.execute(
            "SELECT s.rowid FROM search s JOIN passages p ON p.id = s.rowid"
            " WHERE search MATCH ? AND p.book_id IN (SELECT value FROM json_each(?))"
            " ORDER BY bm25(search, 4.0, 2.0, 1.0) LIMIT ?",
            (" OR ".join(f'"{w}"' for w in dict.fromkeys(words)), json.dumps(book_ids), limit),
        )
        return [r[0] for r in rows]

    def by_meaning(
        self, vector: np.ndarray, model: str, book_ids: list[int], limit: int = 30
    ) -> list[int]:
        rows = self.db.execute(
            "SELECT v.passage_id, v.vector FROM vectors v JOIN passages p ON p.id = v.passage_id"
            " WHERE v.model = ? AND p.book_id IN (SELECT value FROM json_each(?))",
            (model, json.dumps(book_ids)),
        ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32)
        scores = matrix.reshape(len(rows), -1) @ vector
        return [rows[i][0] for i in np.argsort(-scores)[:limit]]

    # --- embeddings ---

    def missing_vectors(self, model: str) -> int:
        return self.db.execute(
            "SELECT count(*) FROM passages WHERE id NOT IN"
            " (SELECT passage_id FROM vectors WHERE model = ?)",
            (model,),
        ).fetchone()[0]

    def embed_missing(
        self,
        model: str,
        embed: Callable[[list[str]], np.ndarray],
        progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> int:
        """Embed whatever this model hasn't seen. Safe to stop and run again."""
        rows = self.db.execute(
            "SELECT id, path, text FROM passages WHERE id NOT IN"
            " (SELECT passage_id FROM vectors WHERE model = ?)",
            (model,),
        ).fetchall()
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            vectors = embed([f"{path}\n{text}" for _, path, text in batch])
            with self.db:
                self.db.executemany(
                    "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                    [(row[0], model, v.tobytes()) for row, v in zip(batch, vectors)],
                )
            progress(start + len(batch), len(rows))
        return len(rows)


STOPWORDS = frozenset(
    "a an and any are as at be been but by can could do does did for from get gets had has have he"
    " her him his how i if in into is it its just like me my of on or our she should so some than"
    " that the their them then there these they this to up us was we were what when where which"
    " while who why will with would you your".split()
)
