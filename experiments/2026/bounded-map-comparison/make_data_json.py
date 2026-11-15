#!/usr/bin/env python3
"""
Generate a Plotly-friendly dataset JSON with xs/ys/appids from the embeddings database.
Outputs: {"xs": [...], "ys": [...], "appids": [...]}
Requires:
- At least some description and/or review embeddings generated (depending on settings)
"""
import argparse
import json
import pickle
import sqlite3
import time
from typing import Iterable, List, Sequence, Tuple
from pathlib import Path
import os

import numpy as np
from tqdm import trange
from sklearn.decomposition import PCA
import umap

# Defaults
DEFAULT_DB_PATH = "../steam_qwen3.db"
DEFAULT_OUTPUT = "data/data.json"
DEFAULT_PLOT_TYPE = "exclusive-mixed"  # description | reviews | mixed | exclusive-mixed
DEFAULT_REVIEW_WEIGHT = 0.7
DEFAULT_BATCH_SIZE = 100
PCA_COMPONENTS = 50
RANDOM_STATE = 42


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
        (table_name,),
    )
    exists = cur.fetchone() is not None
    cur.close()
    return exists


def pool_description_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """
    Description embeddings should be 2-D (chunks x dim). Mean-pool across chunks.
    """
    rows: List[np.ndarray] = []
    for emb in embeddings:
        arr = np.asarray(emb)
        if arr.size == 0:
            raise ValueError("Empty description embedding array")
        if arr.ndim != 2:
            raise ValueError(f"Description embedding has rank {arr.ndim}, expected 2; shape={arr.shape}")
        rows.extend([arr[i] for i in range(arr.shape[0])])
    mean = np.sum(rows, axis=0) / len(rows)
    return mean / np.linalg.norm(mean)


def pool_review_embeddings(embeddings: dict) -> np.ndarray:
    """
    Review embeddings arrive as a dict of review_id -> 2-D array (chunks x dim).
    Mean-pool across all review chunks.
    """
    rows: List[np.ndarray] = []
    for review_embedding in embeddings.values():
        arr = np.asarray(review_embedding)
        if arr.size == 0:
            raise ValueError("Empty review embedding array")
        if arr.ndim != 2:
            raise ValueError(f"Review embedding has rank {arr.ndim}, expected 2; shape={arr.shape}")
        rows.extend([arr[i] for i in range(arr.shape[0])])
    mean = np.sum(rows, axis=0) / len(rows)
    return mean / np.linalg.norm(mean)


def get_any_description_embedding(conn: sqlite3.Connection) -> np.ndarray:
    cur = conn.cursor()
    cur.execute("SELECT embedding FROM description_embeddings LIMIT 1")
    row = cur.fetchone()
    cur.close()
    if not row:
        raise RuntimeError("No description embeddings found")
    return pickle.loads(row[0])


def get_description_embeddings_for_appid(conn: sqlite3.Connection, appid: int) -> List[np.ndarray]:
    cur = conn.cursor()
    cur.execute("SELECT embedding FROM description_embeddings WHERE appid = ?", (appid,))
    results = cur.fetchall()
    cur.close()
    return [pickle.loads(embedding) for embedding, in results]


def get_review_embeddings_for_appid(conn: sqlite3.Connection, appid: int) -> dict:
    cur = conn.cursor()
    cur.execute("SELECT recommendationid, embedding FROM review_embeddings WHERE appid = ?", (appid,))
    results = cur.fetchall()
    cur.close()
    return {recommendationid: pickle.loads(embedding) for recommendationid, embedding in results}

def get_review_singledocument_embeddings_for_appid(conn: sqlite3.Connection, appid: int) -> List[np.ndarray]:
    cur = conn.cursor()
    cur.execute("SELECT embedding FROM review_singledocument_embeddings WHERE appid = ?", (appid,))
    results = cur.fetchall()
    cur.close()
    return [pickle.loads(embedding) for embedding, in results]

def get_appids_with_reviews(conn: sqlite3.Connection, use_single_review_doc: bool = False) -> List[int]:
    cur = conn.cursor()
    if use_single_review_doc:
        cur.execute("SELECT DISTINCT appid FROM review_singledocument_embeddings")
    else:
        cur.execute("SELECT DISTINCT appid FROM review_embeddings")
    results = cur.fetchall()
    cur.close()
    return [appid for appid, in results]


def get_appids_with_descriptions(conn: sqlite3.Connection) -> List[int]:
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT appid FROM description_embeddings")
    results = cur.fetchall()
    cur.close()
    return [appid for appid, in results]


def get_reviews_by_appid_batched(
    conn: sqlite3.Connection,
    page_size: int = 1000,
    use_single_review_doc: bool = False,
) -> Iterable[List[Tuple[int, np.ndarray]]]:
    appids = get_appids_with_reviews(conn, use_single_review_doc=use_single_review_doc)
    for i in trange(0, len(appids), page_size):
        page: List[Tuple[int, np.ndarray]] = []
        for appid in appids[i:i + page_size]:
            if use_single_review_doc:
                pooled = pool_description_embeddings(get_review_singledocument_embeddings_for_appid(conn, appid))
            else:
                pooled = pool_review_embeddings(get_review_embeddings_for_appid(conn, appid))
            page.append((appid, pooled))
        yield page


def get_mixed_by_appid_batched(
    conn: sqlite3.Connection,
    page_size: int,
    review_weight: float,
    use_single_review_doc: bool = False,
) -> Iterable[List[Tuple[int, np.ndarray]]]:
    appids_with_description_embeddings = set(get_appids_with_descriptions(conn))
    appids_with_reviews = set(get_appids_with_reviews(conn, use_single_review_doc=use_single_review_doc))
    appids = list(appids_with_description_embeddings.union(appids_with_reviews))

    for i in trange(0, len(appids), page_size, desc="Loading embeddings..."):
        page = []
        for appid in appids[i:i + page_size]:
            all_description_embeddings = get_description_embeddings_for_appid(conn, appid)
            if use_single_review_doc:
                all_review_singledocument_embeddings = get_review_singledocument_embeddings_for_appid(conn, appid)
                has_reviews = len(all_review_singledocument_embeddings) > 0
            else:
                all_review_embeddings = get_review_embeddings_for_appid(conn, appid)
                has_reviews = len(all_review_embeddings) > 0

            if not has_reviews and len(all_description_embeddings) == 0:
                continue

            if not has_reviews:
                description_embedding = pool_description_embeddings(all_description_embeddings)
                page.append((appid, description_embedding))
            elif len(all_description_embeddings) == 0:
                if use_single_review_doc:
                    review_embedding = pool_description_embeddings(all_review_singledocument_embeddings)
                else:
                    review_embedding = pool_review_embeddings(all_review_embeddings)
                page.append((appid, review_embedding))
            else:
                description_embedding = pool_description_embeddings(all_description_embeddings)
                if use_single_review_doc:
                    review_embedding = pool_description_embeddings(all_review_singledocument_embeddings)
                else:
                    review_embedding = pool_review_embeddings(all_review_embeddings)
                final_embedding = review_weight * review_embedding + (1.0 - review_weight) * description_embedding
                page.append((appid, final_embedding))
        yield page


def get_exclusive_mixed_by_appid_batched(
    conn: sqlite3.Connection,
    page_size: int,
    review_weight: float,
    use_single_review_doc: bool = False,
) -> Iterable[List[Tuple[int, np.ndarray]]]:
    appids_with_description_embeddings = set(get_appids_with_descriptions(conn))
    appids_with_reviews = set(get_appids_with_reviews(conn, use_single_review_doc=use_single_review_doc))
    appids = list(appids_with_description_embeddings.intersection(appids_with_reviews))

    for i in trange(0, len(appids), page_size, desc="Loading embeddings..."):
        page = []
        for appid in appids[i:i + page_size]:
            description_embedding = pool_description_embeddings(get_description_embeddings_for_appid(conn, appid))
            if use_single_review_doc:
                review_embedding = pool_description_embeddings(get_review_singledocument_embeddings_for_appid(conn, appid))
            else:
                review_embedding = pool_review_embeddings(get_review_embeddings_for_appid(conn, appid))
            final_embedding = review_weight * review_embedding + (1.0 - review_weight) * description_embedding
            final_embedding = final_embedding / np.linalg.norm(final_embedding)
            page.append((appid, final_embedding))
        yield page

def build_embeddings(
    conn: sqlite3.Connection,
    plot_type: str,
    review_weight: float,
    batch_size: int,
    use_single_review_doc: bool = False,
) -> Tuple[List[int], List[np.ndarray]]:
    appids: List[int] = []
    embeddings: List[np.ndarray] = []

    if plot_type == "description":
        for appid in get_appids_with_descriptions(conn):
            appids.append(appid)
            embeddings.append(pool_description_embeddings(get_description_embeddings_for_appid(conn, appid)))
    elif plot_type == "reviews":
        for batch in get_reviews_by_appid_batched(conn, batch_size, use_single_review_doc=use_single_review_doc):
            for appid, pooled in batch:
                appids.append(appid)
                embeddings.append(pooled)
    elif plot_type == "exclusive-mixed":
        for batch in get_exclusive_mixed_by_appid_batched(conn, batch_size, review_weight, use_single_review_doc=use_single_review_doc):
            batch_appids, batch_embeddings = zip(*batch)
            appids.extend(batch_appids)
            embeddings.extend(batch_embeddings)
    else:
        for batch in get_mixed_by_appid_batched(conn, batch_size, review_weight, use_single_review_doc=use_single_review_doc):
            if not batch:
                continue
            batch_appids, batch_embeddings = zip(*batch)
            appids.extend(batch_appids)
            embeddings.extend(batch_embeddings)

    return appids, embeddings


def reduce_embeddings(embeddings: np.ndarray) -> np.ndarray:
    print("Running PCA to reduce dimensionality to 50...")
    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
    embeddings_pca = pca.fit_transform(embeddings)

    print("Running UMAP to reduce dimensionality to 2D...")
    #umap_reducer = umap.UMAP(n_components=2)
    umap_reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.01,
        n_components=2,
        metric="cosine",
        init="spectral",
        #random_state=42
    )

    return umap_reducer.fit_transform(embeddings_pca)


def validate_embeddings(appids: List[int], embeddings: List[np.ndarray]) -> Tuple[np.ndarray, Tuple[int, ...]]:
    if len(appids) != len(embeddings):
        raise ValueError(f"Appid count ({len(appids)}) does not match embeddings count ({len(embeddings)})")
    if not embeddings:
        raise ValueError("No embeddings were generated")

    expected_shape = None
    validated = []
    for appid, emb in zip(appids, embeddings):
        arr = np.asarray(emb)
        if arr.size == 0:
            raise ValueError(f"Empty embedding for appid {appid}")
        if expected_shape is None:
            expected_shape = arr.shape
        if arr.shape != expected_shape:
            raise ValueError(f"Inconsistent embedding shape for appid {appid}: got {arr.shape}, expected {expected_shape}")
        validated.append(arr)

    return np.stack(validated), expected_shape


def main():
    parser = argparse.ArgumentParser(description="Generate data.json for Plotly graph")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to SQLite database")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--plot-type", default=DEFAULT_PLOT_TYPE, choices=["description", "reviews", "mixed", "exclusive-mixed"], help="Embedding combination strategy")
    parser.add_argument("--review-weight", type=float, default=DEFAULT_REVIEW_WEIGHT, help="Weight for review embeddings when mixing")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for loading embeddings")
    parser.add_argument(
        "--use-single-review-doc",
        action="store_true",
        help="Use aggregated per-app review embeddings from review_singledocument_embeddings (instead of per-review review_embeddings).",
    )
    args = parser.parse_args()

    if not os.path.exists(args.db):
        print(f"ERROR: Input database \"{args.db}\" does not exist.")
        return
    
    conn = sqlite3.connect(args.db)
    if args.use_single_review_doc and not table_exists(conn, "review_singledocument_embeddings"):
        raise RuntimeError(
            "Requested --use-single-review-doc but table review_singledocument_embeddings does not exist in this DB. "
            "Re-run 02_embeddingdataset/run.py with --single-review-doc to populate it."
        )

    start_time = time.time()
    any_embedding = np.asarray(get_any_description_embedding(conn))
    print(f"Sample stored embedding shape: {any_embedding.shape}")

    appids, embeddings = build_embeddings(
        conn,
        args.plot_type,
        args.review_weight,
        args.batch_size,
        use_single_review_doc=args.use_single_review_doc,
    )
    embeddings_np, expected_shape = validate_embeddings(appids, embeddings)
    print(f"Validated embedding shape: {expected_shape}")

    reduced = reduce_embeddings(embeddings_np)

    payload = {
      "xs": reduced[:, 0].tolist(),
      "ys": reduced[:, 1].tolist(),
      "appids": list(map(int, appids))
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(payload, f)

    elapsed = time.time() - start_time
    print(f"Wrote {len(appids)} points to {args.output} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
