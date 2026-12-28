"""Build a compact SQLite FTS5 database (+ .gz) from data/processed/sources.json and chunks.jsonl."""

from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
SOURCES_PATH = PROCESSED_DIR / "sources.json"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
DB_PATH = PROCESSED_DIR / "knowledge_base.db"
GZ_PATH = PROCESSED_DIR / "knowledge_base.db.gz"


def build_sqlite_db() -> None:
    if not SOURCES_PATH.is_file() or not CHUNKS_PATH.is_file():
        raise FileNotFoundError("data/processed/sources.json or chunks.jsonl not found.")

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=OFF;")
    conn.execute("PRAGMA synchronous=OFF;")
    conn.execute("PRAGMA temp_store=MEMORY;")

    conn.execute(
        """
        CREATE TABLE sources (
            source_id TEXT PRIMARY KEY,
            source_json TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id TEXT UNIQUE NOT NULL,
            source_id TEXT NOT NULL,
            full_title TEXT NOT NULL,
            edition TEXT NOT NULL,
            language TEXT NOT NULL,
            specialty TEXT NOT NULL,
            chapter_number TEXT NOT NULL,
            chapter_title TEXT NOT NULL,
            page_number TEXT NOT NULL,
            text TEXT NOT NULL,
            contextual_text TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX idx_chunks_source ON chunks(source_id);")
    conn.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            contextual_text,
            content='chunks',
            content_rowid='id',
            tokenize='unicode61'
        );
        """
    )

    sources_data = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    conn.executemany(
        "INSERT INTO sources(source_id, source_json) VALUES (?, ?)",
        [(s["source_id"], json.dumps(s, ensure_ascii=False)) for s in sources_data],
    )

    batch = []
    total = 0
    with CHUNKS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            batch.append(
                (
                    c["chunk_id"],
                    c["source_id"],
                    c["full_title"],
                    c["edition"],
                    c["language"],
                    c["specialty"],
                    c["chapter_number"],
                    c["chapter_title"],
                    c["page_number"],
                    c["text"],
                    c["contextual_text"],
                )
            )
            if len(batch) >= 2000:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO chunks(
                        chunk_id, source_id, full_title, edition, language,
                        specialty, chapter_number, chapter_title, page_number,
                        text, contextual_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                total += len(batch)
                batch.clear()
    if batch:
        conn.executemany(
            """
            INSERT OR IGNORE INTO chunks(
                chunk_id, source_id, full_title, edition, language,
                specialty, chapter_number, chapter_title, page_number,
                text, contextual_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
        total += len(batch)

    print(f"Inserted {len(sources_data)} sources and {total} chunks. Building FTS5 index...")
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');")
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()

    print(f"Built {DB_PATH} ({DB_PATH.stat().st_size / (1024 * 1024):.1f} MB). Compressing...")
    with DB_PATH.open("rb") as f_in, gzip.open(GZ_PATH, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"Compressed {GZ_PATH} ({GZ_PATH.stat().st_size / (1024 * 1024):.1f} MB).")


if __name__ == "__main__":
    build_sqlite_db()
