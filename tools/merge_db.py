#!/usr/bin/env python3
import argparse
import sqlite3
import sys
from pathlib import Path
_ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(_ROOT.parent if _ROOT.name=='tools' else _ROOT))
from shared.storage.paths import validate_destination, resolved
from shared.storage.database import connect

def qident(name: str) -> str:
    # Safe-ish quoting for identifiers (table/column names).
    # (Doesn't allow injecting extra quotes.)
    return '"' + name.replace('"', '""') + '"'

def get_table_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    # PRAGMA table_info doesn't accept parameters, so we have to inline identifiers safely.
    sql = f"PRAGMA {qident(schema)}.table_info({qident(table)})"
    rows = conn.execute(sql).fetchall()
    if not rows:
        raise RuntimeError(f"Table not found: {schema}.{table}")
    # row format: cid, name, type, notnull, dflt_value, pk
    return [r[1] for r in rows]

def table_exists(conn: sqlite3.Connection, table: str, schema: str = "main") -> bool:
    row = conn.execute(
        f"SELECT 1 FROM {qident(schema)}.sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None

def merge_table(dest_db: str, src_db: str, table: str, replace: bool = False) -> int:
    dest_db = validate_destination(dest_db, upstream=src_db)
    src_db = resolved(src_db)
    if table.lower().startswith('rp_'):
        raise ValueError('Raw source merges cannot copy processing tables')
    conn = connect(dest_db, adapt=False)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("ATTACH DATABASE ? AS src", (src_db.as_uri()+'?mode=ro',))

        if not table_exists(conn, table, "main"):
            raise RuntimeError(f"Destination DB missing table: main.{table}")
        if not table_exists(conn, table, "src"):
            raise RuntimeError(f"Source DB missing table: src.{table}")

        dest_cols = get_table_columns(conn, table, "main")
        src_cols = get_table_columns(conn, table, "src")
        if dest_cols != src_cols:
            raise RuntimeError(
                "Column mismatch between tables.\n"
                f"dest columns: {dest_cols}\n"
                f" src columns: {src_cols}"
            )

        col_list = ", ".join(qident(c) for c in dest_cols)
        conflict_action = "REPLACE" if replace else "IGNORE"

        sql = (
            f"INSERT OR {conflict_action} INTO {qident('main')}.{qident(table)} ({col_list}) "
            f"SELECT {col_list} FROM {qident('src')}.{qident(table)}"
        )

        with conn:
            cur = conn.execute(sql)
            inserted = cur.rowcount if cur.rowcount != -1 else 0

        conn.execute("DETACH DATABASE src")
        return inserted
    finally:
        conn.close()

def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Merge one SQLite table from source DB into destination DB (INSERT OR IGNORE by default).")
    p.add_argument("destination_db", help="Path to an initialized working database (will be modified)")
    p.add_argument("source_db", help="Path to source .db file (read-only)")
    p.add_argument("table", help="Table name to merge")
    p.add_argument(
        "--replace",
        action="store_true",
        help="Use INSERT OR REPLACE to update existing rows instead of INSERT OR IGNORE.",
    )
    args = p.parse_args(argv)

    try:
        inserted = merge_table(args.destination_db, args.source_db, args.table, replace=args.replace)
        action = "Inserted/replaced" if args.replace else "Inserted (or kept)"
        print(f"Done. {action} rows into {args.destination_db}:{args.table}. Inserted count: {inserted}")
        print("Note: a PRIMARY KEY or UNIQUE constraint is required to detect duplicates.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
