#!/usr/bin/env python3
import argparse
import os
import sqlite3
import sys
from pathlib import Path
_ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(_ROOT.parent if _ROOT.name=='tools' else _ROOT))
from shared.storage.paths import validate_destination,resolved

def qident(name: str) -> str:
    # Safe-ish quoting for identifiers (table/column names).
    # (Doesn't allow injecting extra quotes.)
    return '"' + name.replace('"', '""') + '"'

def table_exists(conn: sqlite3.Connection, table: str, schema: str = "main") -> bool:
    row = conn.execute(
        f"SELECT 1 FROM {qident(schema)}.sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None

def get_table_sql(conn: sqlite3.Connection, table: str, schema: str = "main") -> str:
    row = conn.execute(
        f"SELECT sql FROM {qident(schema)}.sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    if not row or not row[0]:
        raise RuntimeError(f"Table not found or has no SQL: {schema}.{table}")
    return row[0]

def get_related_sql(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    rows = conn.execute(
        f"SELECT type, name, sql FROM {qident(schema)}.sqlite_master "
        "WHERE tbl_name=? AND type IN ('index','trigger','view') "
        "ORDER BY type, name",
        (table,),
    ).fetchall()
    sqls = []
    for _, name, sql in rows:
        if sql and not name.startswith('rp_'):
            sqls.append(sql)
    return sqls

def extract_tables(dest_db: str, src_db: str, tables: list[str]) -> None:
    dest_db=validate_destination(dest_db,upstream=src_db)
    src_db=resolved(src_db)
    if any(t.lower().startswith('rp_') for t in tables):raise ValueError('Raw extraction cannot copy processing tables')
    conn = sqlite3.connect(dest_db,uri=True)
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("ATTACH DATABASE ? AS src", (src_db.as_uri()+'?mode=ro',))

        missing = [t for t in tables if not table_exists(conn, t, "src")]
        if missing:
            raise RuntimeError(f"Source DB missing table(s): {', '.join(missing)}")

        for table in tables:
            create_sql = get_table_sql(conn, table, "src")
            with conn:
                conn.execute(create_sql)
                conn.execute(
                    f"INSERT INTO {qident('main')}.{qident(table)} "
                    f"SELECT * FROM {qident('src')}.{qident(table)}"
                )

        # Create indexes/triggers/views after data copy.
        for table in tables:
            for sql in get_related_sql(conn, table, "src"):
                with conn:
                    conn.execute(sql)

        conn.execute("DETACH DATABASE src")
    finally:
        conn.close()

def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description="Extract one or more tables from a SQLite DB into a new DB."
    )
    p.add_argument("source_db", help="Path to source .db file (read-only)")
    p.add_argument("destination_db", help="Path to destination .db file (will be created)")
    p.add_argument("tables", nargs="+", help="Table name(s) to extract")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination DB if it already exists.",
    )
    args = p.parse_args(argv)

    try:
        args.destination_db=validate_destination(args.destination_db,upstream=args.source_db)
        if any(t.lower().startswith('rp_') for t in args.tables):
            raise ValueError('Raw extraction cannot copy processing tables')
        if os.path.exists(args.destination_db):
            if not args.overwrite:
                raise RuntimeError(
                    f"Destination DB exists: {args.destination_db} (use --overwrite to replace)"
                )
            if any(Path(str(args.destination_db)+suffix).exists() for suffix in ['-wal','-shm','-journal']):
                raise RuntimeError('Close/checkpoint the disposable destination before overwriting it')
            os.remove(args.destination_db)

        extract_tables(args.destination_db, args.source_db, args.tables)
        print(f"Done. Extracted {len(args.tables)} table(s) into {args.destination_db}")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
