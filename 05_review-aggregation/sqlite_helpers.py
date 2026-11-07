"""Read existing embeddings without importing a model or changing the database."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import pickle
import sqlite3
from typing import Optional

import numpy as np


def source_files(path: Path) -> dict:
    """Cheap file identity, not a checksum of the entire (potentially huge) DB."""
    result = {}
    for suffix in ("", "-wal"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            stat = candidate.stat()
            result[candidate.name] = {
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "device": stat.st_dev,
                "inode": stat.st_ino,
            }
    return result


def create_connection(path: Path, immutable: bool = False) -> sqlite3.Connection:
    path = path.expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not a database file: {path}")
    if immutable and any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm")):
        raise ValueError("Immutable reads require an idle copy without WAL/SHM sidecars")
    uri = path.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    # All selection and extraction queries share a single SQLite read snapshot.
    conn.execute("BEGIN")
    return conn


def validate_schema(conn: sqlite3.Connection, include_descriptions: bool) -> None:
    required = {"review_embeddings": {"appid", "recommendationid", "embedding"}}
    if include_descriptions:
        required["description_embeddings"] = {"appid", "embedding"}
    for table, columns in required.items():
        actual = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not columns.issubset(actual):
            raise ValueError(f"{table} is missing required columns: {sorted(columns - actual)}")


def snapshot_metadata(conn: sqlite3.Connection, path: Path, immutable: bool) -> dict:
    schema = list(conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
    ))
    return {
        "path": str(path),
        "open_mode": "ro&immutable=1" if immutable else "ro",
        "files_before": source_files(path),
        "identity_method": "File stats and schema hash; not a full database content hash",
        "schema_sha256": hashlib.sha256(repr(schema).encode("utf-8")).hexdigest(),
        "schema_version": conn.execute("PRAGMA schema_version").fetchone()[0],
        "user_version": conn.execute("PRAGMA user_version").fetchone()[0],
        "journal_mode": conn.execute("PRAGMA journal_mode").fetchone()[0],
    }


def select_appids(conn: sqlite3.Connection, appids: Optional[list], limit: int) -> list:
    if appids:
        selected = sorted(set(appids))
        for appid in selected:
            if conn.execute(
                "SELECT 1 FROM review_embeddings WHERE appid = ? LIMIT 1", (appid,)
            ).fetchone() is None:
                raise ValueError(f"App {appid} has no review embeddings")
        return selected
    return [row[0] for row in conn.execute(
        "SELECT DISTINCT appid FROM review_embeddings ORDER BY appid LIMIT ?", (limit,)
    )]


def review_counts(conn: sqlite3.Connection, include_descriptions: bool = False) -> dict:
    """Scan the appid index, not embedding blobs, to enumerate eligible games."""
    having = (
        "HAVING EXISTS (SELECT 1 FROM description_embeddings AS d WHERE d.appid = r.appid) "
        if include_descriptions else ""
    )
    return dict(conn.execute(
        "SELECT r.appid, COUNT(*) FROM review_embeddings AS r GROUP BY r.appid " + having +
        "ORDER BY r.appid"
    ))


def decode_embedding(blob: bytes, label: str, dimensions: Optional[int]) -> np.ndarray:
    # The repository's embedding writers store trusted local pickle blobs.
    try:
        chunks = np.asarray(pickle.loads(blob), dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"{label}: cannot decode embedding: {exc}") from exc
    if chunks.ndim != 2 or 0 in chunks.shape:
        raise ValueError(f"{label}: expected nonempty (chunks, dimensions), got {chunks.shape}")
    if dimensions is not None and chunks.shape[1] != dimensions:
        raise ValueError(f"{label}: expected {dimensions} dimensions, got {chunks.shape[1]}")
    if not np.isfinite(chunks).all():
        raise ValueError(f"{label}: embedding contains non-finite float32 values")
    return chunks


@dataclass
class GameEmbeddings:
    appid: int
    review_ids: np.ndarray
    review_chunks: np.ndarray
    review_chunk_offsets: np.ndarray
    description_chunks: Optional[np.ndarray]
    input_sha256: str

    @property
    def dimensions(self) -> int:
        return self.review_chunks.shape[1]


def load_game(
    conn: sqlite3.Connection,
    appid: int,
    dimensions: Optional[int] = None,
    include_descriptions: bool = False,
) -> GameEmbeddings:
    """Materialize only one game; convert each decoded review immediately."""
    review_ids, arrays, offsets = [], [], [0]
    digest = hashlib.sha256()

    def fingerprint(label: str, blob: bytes) -> None:
        digest.update(f"{label}:{len(blob)}:".encode("ascii"))
        digest.update(blob)

    cursor = conn.execute(
        "SELECT recommendationid, embedding FROM review_embeddings "
        "WHERE appid = ? ORDER BY recommendationid", (appid,)
    )
    try:
        for review_id, blob in cursor:
            chunks = decode_embedding(blob, f"App {appid}, review {review_id}", dimensions)
            dimensions = chunks.shape[1]
            review_ids.append(review_id)
            arrays.append(chunks)
            offsets.append(offsets[-1] + chunks.shape[0])
            fingerprint(f"app:{appid}:review:{review_id}", blob)
    finally:
        cursor.close()
    if not arrays:
        raise ValueError(f"App {appid} has no review embeddings")

    description = None
    if include_descriptions:
        row = conn.execute(
            "SELECT embedding FROM description_embeddings WHERE appid = ?", (appid,)
        ).fetchone()
        if row is None:
            raise ValueError(f"App {appid} has no description embedding")
        description = decode_embedding(row[0], f"App {appid}, description", dimensions)
        fingerprint(f"app:{appid}:description", row[0])

    return GameEmbeddings(
        appid=appid,
        review_ids=np.asarray(review_ids, dtype=np.int64),
        review_chunks=np.concatenate(arrays, axis=0),
        review_chunk_offsets=np.asarray(offsets, dtype=np.int64),
        description_chunks=description,
        input_sha256=digest.hexdigest(),
    )
