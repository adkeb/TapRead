from __future__ import annotations

"""
SQLite Textbook Catalog & Compilation State Store.

Indexes all PDFs under TEXTBOOK_ROOT (56 textbooks across 小学英语 / 初中英语 / 高中英语)
into SQLite (`data/englishi.db`) and tracks pre-compiled static point-and-read pages.
"""

import hashlib
from pathlib import Path
import re
import sqlite3
import time
from typing import Optional

from backend.config import BOOKS_DATA_DIR, DB_PATH, TEXTBOOK_ROOT, ensure_dirs
from backend.pipeline.pdf_render import get_pdf_page_count
from backend.schemas import BookSummary

_PAGE_JSON_RE = re.compile(r"^p(\d{3})\.json$")


class TextbookCatalog:
    def __init__(self, db_path: Path = DB_PATH, textbook_root: Path = TEXTBOOK_ROOT) -> None:
        ensure_dirs()
        self.db_path = db_path
        self.textbook_root = textbook_root
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (
                    book_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    edition TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    pdf_path TEXT NOT NULL UNIQUE,
                    page_count INTEGER NOT NULL,
                    file_size_mb REAL NOT NULL,
                    indexed_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS compiled_pages (
                    book_id TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    utterance_count INTEGER NOT NULL DEFAULT 0,
                    compiled_at REAL NOT NULL,
                    PRIMARY KEY (book_id, page_num),
                    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def make_book_id(rel_path: Path) -> str:
        digest = hashlib.sha1(rel_path.as_posix().encode("utf-8")).hexdigest()[:10]
        return f"bk_{digest}"

    def _scan_compiled_pages_on_disk(self, book_id: str) -> list[int]:
        bdir = BOOKS_DATA_DIR / book_id
        if not bdir.exists():
            return []
        pages: list[int] = []
        for f in bdir.iterdir():
            m = _PAGE_JSON_RE.match(f.name)
            if m:
                pages.append(int(m.group(1)))
        return sorted(pages)

    def reindex(self) -> list[BookSummary]:
        """Scan TEXTBOOK_ROOT for all PDFs and upsert into SQLite."""
        if not self.textbook_root.exists():
            return []

        now = time.time()
        pdfs = sorted(self.textbook_root.rglob("*.pdf"))
        seen_ids: set[str] = set()

        with self._connect() as conn:
            for pdf in pdfs:
                if pdf.name.startswith("."):
                    continue
                # Skip exact byte-identical Google Drive sync duplicates like "foo (1).pdf"
                m_dup = re.match(r"^(.+?)\s+\(\d+\)\.pdf$", pdf.name)
                if m_dup:
                    sibling = pdf.with_name(f"{m_dup.group(1)}.pdf")
                    if sibling.exists() and sibling.stat().st_size == pdf.stat().st_size:
                        continue
                rel = pdf.relative_to(self.textbook_root)
                parts = rel.parts
                stage = parts[0] if len(parts) >= 2 else "未分类"
                edition = parts[1] if len(parts) >= 3 else "通用版"
                book_id = self.make_book_id(rel)
                seen_ids.add(book_id)

                title = pdf.stem
                size_mb = round(pdf.stat().st_size / (1024 * 1024), 2)
                # Avoid eagerly downloading all cloud-only Google Drive PDFs during directory scan;
                # resolve & cache exact page_count lazily when a book is opened or compiled.
                existing = conn.execute(
                    "SELECT page_count, file_size_mb FROM books WHERE book_id = ?",
                    (book_id,),
                ).fetchone()
                if existing and abs(existing["file_size_mb"] - size_mb) < 0.01:
                    page_count = int(existing["page_count"])
                else:
                    page_count = 0

                conn.execute(
                    """
                    INSERT INTO books (book_id, title, stage, edition, filename, pdf_path, page_count, file_size_mb, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(book_id) DO UPDATE SET
                        title=excluded.title,
                        stage=excluded.stage,
                        edition=excluded.edition,
                        filename=excluded.filename,
                        pdf_path=excluded.pdf_path,
                        page_count=excluded.page_count,
                        file_size_mb=excluded.file_size_mb,
                        indexed_at=excluded.indexed_at
                    """,
                    (book_id, title, stage, edition, pdf.name, str(pdf), page_count, size_mb, now),
                )

                # Sync any already-compiled pages on disk
                for pnum in self._scan_compiled_pages_on_disk(book_id):
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO compiled_pages (book_id, page_num, utterance_count, compiled_at)
                        VALUES (?, ?, 0, ?)
                        """,
                        (book_id, pnum, now),
                    )

            # Prune removed PDFs
            if seen_ids:
                placeholders = ",".join("?" for _ in seen_ids)
                conn.execute(
                    f"DELETE FROM books WHERE book_id NOT IN ({placeholders})",
                    tuple(seen_ids),
                )

        return self.list_books()

    def ensure_indexed(self) -> None:
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        if cnt == 0 and self.textbook_root.exists():
            self.reindex()

    def update_page_count(self, book_id: str, page_count: int) -> None:
        if page_count <= 0:
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE books SET page_count = ? WHERE book_id = ?",
                (page_count, book_id),
            )

    def mark_page_compiled(self, book_id: str, page_num: int, utterance_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO compiled_pages (book_id, page_num, utterance_count, compiled_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(book_id, page_num) DO UPDATE SET
                    utterance_count=excluded.utterance_count,
                    compiled_at=excluded.compiled_at
                """,
                (book_id, page_num, utterance_count, time.time()),
            )

    def _compiled_map(self, conn: sqlite3.Connection) -> dict[str, list[int]]:
        rows = conn.execute(
            "SELECT book_id, page_num FROM compiled_pages ORDER BY book_id, page_num"
        ).fetchall()
        out: dict[str, list[int]] = {}
        for r in rows:
            out.setdefault(r["book_id"], []).append(int(r["page_num"]))
        return out

    def list_books(
        self,
        stage: Optional[str] = None,
        edition: Optional[str] = None,
        q: Optional[str] = None,
    ) -> list[BookSummary]:
        self.ensure_indexed()
        clauses: list[str] = []
        params: list[str] = []
        if stage:
            clauses.append("stage = ?")
            params.append(stage)
        if edition:
            clauses.append("edition = ?")
            params.append(edition)
        if q:
            clauses.append("(title LIKE ? OR edition LIKE ? OR stage LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM books {where} ORDER BY stage, edition, title",
                params,
            ).fetchall()
            cmap = self._compiled_map(conn)

        return [
            BookSummary(
                book_id=r["book_id"],
                title=r["title"],
                stage=r["stage"],
                edition=r["edition"],
                filename=r["filename"],
                page_count=int(r["page_count"]),
                compiled_pages=sorted(
                    set(cmap.get(r["book_id"], [])) | set(self._scan_compiled_pages_on_disk(r["book_id"]))
                ),
                file_size_mb=float(r["file_size_mb"]),
            )
            for r in rows
        ]

    def get_book(self, book_id: str) -> Optional[tuple[BookSummary, Path]]:
        self.ensure_indexed()
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
            if not r:
                return None
            pages = [
                int(x["page_num"])
                for x in conn.execute(
                    "SELECT page_num FROM compiled_pages WHERE book_id = ? ORDER BY page_num",
                    (book_id,),
                ).fetchall()
            ]
        pdf_path = Path(r["pdf_path"])
        page_count = int(r["page_count"])
        if page_count <= 0 and pdf_path.exists():
            try:
                page_count = get_pdf_page_count(pdf_path)
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE books SET page_count = ? WHERE book_id = ?",
                        (page_count, book_id),
                    )
            except Exception:
                page_count = 0

        summary = BookSummary(
            book_id=r["book_id"],
            title=r["title"],
            stage=r["stage"],
            edition=r["edition"],
            filename=r["filename"],
            page_count=page_count,
            compiled_pages=sorted(set(pages) | set(self._scan_compiled_pages_on_disk(book_id))),
            file_size_mb=float(r["file_size_mb"]),
        )
        return summary, pdf_path

    def find_book_by_query(self, query: str) -> Optional[tuple[BookSummary, Path]]:
        direct = self.get_book(query)
        if direct:
            return direct
        matches = self.list_books(q=query)
        if not matches:
            return None
        return self.get_book(matches[0].book_id)
