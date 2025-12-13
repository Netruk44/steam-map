import gc
import logging
import os
import queue
import threading
from typing import Any, Dict, List, Tuple

import click

import sqlite_helpers
from qwen3_model import Qwen3Model


COLOR_DARK_GREY = "\x1b[38;5;240m"
COLOR_BOLD = "\x1b[1m"
COLOR_RESET = "\x1b[0m"
LOGGING_FORMAT = (
    COLOR_DARK_GREY + "[%(asctime)s - %(name)s]" + COLOR_RESET + COLOR_BOLD + " %(levelname)s:"
    + COLOR_RESET + " %(message)s"
)


def clear_model_cache(model: Any):
    """
    Free cached inference buffers so long runs do not balloon memory usage.
    Falls back to a plain GC sweep if the model has no explicit cache clearer.
    """
    clear_fn = getattr(model, "clear_cache", None)
    if callable(clear_fn):
        clear_fn()
    else:
        gc.collect()


def chunk_document(content: str, model: Any, prefix: str = "") -> List[str]:
    """
    Tokenize and split content into prefix-aware chunks that fit the model context.
    """
    tokens = model.tokenize(content)
    prefix_tokens = model.tokenize(prefix)
    prefix_length = len(prefix_tokens)

    max_chunk_length = model.get_max_document_chunk_length()
    if prefix_length > max_chunk_length:
        raise ValueError("Prefix is too long for model, no room for content remains.")
    if prefix_length > max_chunk_length / 2:
        logging.warning("Embedding prefix takes up half of available context.")

    max_chunk_length -= prefix_length

    chunks: List[str] = []
    for i in range(0, len(tokens), max_chunk_length):
        chunk_tokens = tokens[i : i + max_chunk_length]
        chunk = prefix + model.detokenize(chunk_tokens)
        chunks.append(chunk)
    return chunks


def build_description_prefix(app_data: Dict[str, Any]) -> str:
    app_name = app_data["name"]
    app_platforms = [key for key, value in app_data["platforms"].items() if value]
    app_platforms = ["Unknown"] if len(app_platforms) == 0 else app_platforms

    app_genres = [x["description"] for x in app_data.get("genres", [])]
    app_genres = ["Unknown"] if len(app_genres) == 0 else app_genres

    app_categories = [x["description"] for x in app_data.get("categories", [])]
    app_categories = ["Unknown"] if len(app_categories) == 0 else app_categories

    app_publishers = app_data.get("publishers", ["Unknown"])
    app_developers = app_data.get("developers", ["Unknown"])

    return f"""
Game Title: {app_name}
Supported Platforms: {', '.join(app_platforms)}
Game Genres: {', '.join(app_genres)}
Game Categories: {', '.join(app_categories)}
Publisher: {', '.join(app_publishers)}
Developer: {', '.join(app_developers)}
Game Description:

"""


def build_review_prefix(app_data: Dict[str, Any], app_description: str) -> str:
    app_name = app_data["name"]
    app_platforms = [key for key, value in app_data["platforms"].items() if value]
    app_platforms = ["Unknown"] if len(app_platforms) == 0 else app_platforms

    app_genres = [x["description"] for x in app_data.get("genres", [])]
    app_genres = ["Unknown"] if len(app_genres) == 0 else app_genres

    app_categories = [x["description"] for x in app_data.get("categories", [])]
    app_categories = ["Unknown"] if len(app_categories) == 0 else app_categories

    app_publishers = app_data.get("publishers", ["Unknown"])
    app_developers = app_data.get("developers", ["Unknown"])

    return f"""
Game Title: {app_name}
Supported Platforms: {', '.join(app_platforms)}
Game Genres: {', '.join(app_genres)}
Game Categories: {', '.join(app_categories)}
Publisher: {', '.join(app_publishers)}
Developer: {', '.join(app_developers)}

------

Game Description:

{app_description}

------

Game Review:

"""


def description_prep_worker(
    db: str,
    task_q: "queue.Queue[int]",
    chunk_q: "queue.Queue[Tuple[int, List[str]]]",
    model: Any,
):
    conn = sqlite_helpers.create_connection(db)
    try:
        while True:
            appid = task_q.get()
            if appid is None:
                task_q.task_done()
                break

            try:
                app_data = sqlite_helpers.get_json_for_appid(conn, appid)
                if not app_data:
                    logging.warning(f"No app data for appid {appid}, skipping")
                    continue
                app_description = app_data["detailed_description"]
                description_prefix = build_description_prefix(app_data)
                chunks = chunk_document(app_description, model, prefix=description_prefix)
                chunk_q.put((appid, chunks))
            except Exception as exc:
                logging.error(f"Description prep failed for appid {appid}: {exc}")
            finally:
                task_q.task_done()
    finally:
        conn.close()


def description_model_worker(
    chunk_q: "queue.Queue[Tuple[int, List[str]]]",
    result_q: "queue.Queue[Tuple[int, List[List[float]]]]",
    model: Any,
):
    while True:
        item = chunk_q.get()
        if item is None:
            chunk_q.task_done()
            break

        appid, chunks = item
        try:
            embeddings = [model.generate_embedding_for_document(chunk) for chunk in chunks]
            result_q.put((appid, embeddings))
            clear_model_cache(model)
        except Exception as exc:
            logging.error(f"Embedding failed for appid {appid}: {exc}")
        finally:
            chunk_q.task_done()

    result_q.put(None)


def description_writer_worker(
    db: str, result_q: "queue.Queue[Tuple[int, List[List[float]]]]"
):
    conn = sqlite_helpers.create_connection(db)
    try:
        while True:
            item = result_q.get()
            if item is None:
                result_q.task_done()
                break
            appid, embeddings = item
            try:
                sqlite_helpers.insert_description_embeddings(conn, appid, embeddings)
            except Exception as exc:
                logging.error(f"Failed to write embeddings for appid {appid}: {exc}")
            finally:
                result_q.task_done()
    finally:
        conn.close()


def review_prep_worker(
    db: str,
    task_q: "queue.Queue[int]",
    chunk_q: "queue.Queue[Tuple[int, int, List[str]]]",
    model: Any,
):
    conn = sqlite_helpers.create_connection(db)
    try:
        while True:
            recommendationid = task_q.get()
            if recommendationid is None:
                task_q.task_done()
                break

            try:
                review, appid = sqlite_helpers.get_review_for_recommendationid(
                    conn, recommendationid, include_appid=True
                )
                app_data = sqlite_helpers.get_json_for_appid(conn, appid)
                if not app_data:
                    logging.warning(f"No app data for appid {appid} (rec {recommendationid}), skipping")
                    continue
                app_description = app_data["short_description"]
                review_prefix = build_review_prefix(app_data, app_description)
                chunks = chunk_document(review, model, prefix=review_prefix)
                chunk_q.put((recommendationid, appid, chunks))
            except Exception as exc:
                logging.error(f"Review prep failed for recommendationid {recommendationid}: {exc}")
            finally:
                task_q.task_done()
    finally:
        conn.close()


def review_model_worker(
    chunk_q: "queue.Queue[Tuple[int, int, List[str]]]",
    result_q: "queue.Queue[Tuple[int, int, List[List[float]]]]",
    model: Any,
):
    while True:
        item = chunk_q.get()
        if item is None:
            chunk_q.task_done()
            break

        recommendationid, appid, chunks = item
        try:
            embeddings = [model.generate_embedding_for_document(chunk) for chunk in chunks]
            result_q.put((recommendationid, appid, embeddings))
            clear_model_cache(model)
        except Exception as exc:
            logging.error(f"Embedding failed for recommendationid {recommendationid}: {exc}")
        finally:
            chunk_q.task_done()

    result_q.put(None)


def review_writer_worker(
    db: str, result_q: "queue.Queue[Tuple[int, int, List[List[float]]]]"
):
    conn = sqlite_helpers.create_connection(db)
    try:
        while True:
            item = result_q.get()
            if item is None:
                result_q.task_done()
                break
            recommendationid, appid, embeddings = item
            try:
                sqlite_helpers.insert_review_embeddings(conn, recommendationid, embeddings, appid)
            except Exception as exc:
                logging.error(
                    f"Failed to write embeddings for recommendationid {recommendationid}: {exc}"
                )
            finally:
                result_q.task_done()
    finally:
        conn.close()


def run_description_pipeline(db: str, model: Any, worker_count: int, queue_size: int):
    with sqlite_helpers.create_connection(db) as conn:
        appids_need_updating = sqlite_helpers.get_game_appids_without_description_embeddings(conn)

    if not appids_need_updating:
        logging.info("No description embeddings to update.")
        return

    logging.info(f"Updating {len(appids_need_updating)} description embeddings")

    task_q: "queue.Queue[int]" = queue.Queue()
    chunk_q: "queue.Queue[Tuple[int, List[str]]]" = queue.Queue(maxsize=queue_size)
    result_q: "queue.Queue[Tuple[int, List[List[float]]]]" = queue.Queue(maxsize=queue_size)

    writer_thread = threading.Thread(
        target=description_writer_worker, args=(db, result_q), name="writer-description", daemon=True
    )
    model_thread = threading.Thread(
        target=description_model_worker, args=(chunk_q, result_q, model), name="model-description", daemon=True
    )
    prep_threads = [
        threading.Thread(
            target=description_prep_worker,
            args=(db, task_q, chunk_q, model),
            name=f"prep-description-{i}",
            daemon=True,
        )
        for i in range(worker_count)
    ]

    writer_thread.start()
    model_thread.start()
    for thread in prep_threads:
        thread.start()

    for appid in appids_need_updating:
        task_q.put(appid)
    for _ in prep_threads:
        task_q.put(None)

    task_q.join()
    chunk_q.put(None)

    for thread in prep_threads:
        thread.join()
    model_thread.join()
    result_q.join()
    writer_thread.join()


def run_review_pipeline(db: str, model: Any, worker_count: int, queue_size: int):
    with sqlite_helpers.create_connection(db) as conn:
        recommendationids = sqlite_helpers.get_recommendationids_without_embeddings(conn)

    if not recommendationids:
        logging.info("No review embeddings to update.")
        return

    logging.info(f"Updating {len(recommendationids)} review embeddings")

    task_q: "queue.Queue[int]" = queue.Queue()
    chunk_q: "queue.Queue[Tuple[int, int, List[str]]]" = queue.Queue(maxsize=queue_size)
    result_q: "queue.Queue[Tuple[int, int, List[List[float]]]]" = queue.Queue(maxsize=queue_size)

    writer_thread = threading.Thread(
        target=review_writer_worker, args=(db, result_q), name="writer-review", daemon=True
    )
    model_thread = threading.Thread(
        target=review_model_worker, args=(chunk_q, result_q, model), name="model-review", daemon=True
    )
    prep_threads = [
        threading.Thread(
            target=review_prep_worker,
            args=(db, task_q, chunk_q, model),
            name=f"prep-review-{i}",
            daemon=True,
        )
        for i in range(worker_count)
    ]

    writer_thread.start()
    model_thread.start()
    for thread in prep_threads:
        thread.start()

    for recommendationid in recommendationids:
        task_q.put(recommendationid)
    for _ in prep_threads:
        task_q.put(None)

    task_q.join()
    chunk_q.put(None)

    for thread in prep_threads:
        thread.join()
    model_thread.join()
    result_q.join()
    writer_thread.join()


@click.command()
@click.option("--db", required=True, help="Path to SQLite database")
@click.option(
    "--embed-description",
    default="Represent a video game that is self-described as:",
    help="Embedding instruction for game descriptions",
)
@click.option(
    "--embed-review",
    default="Represent a video game that a player would review as: ",
    help="Embedding instruction for game reviews",
)
@click.option("--model-name", default=None, help="Name of the embedding model to use")
@click.option(
    "--model-type",
    default="qwen3",
    type=click.Choice(["qwen3"], case_sensitive=False),
    help="Embedding model family to use",
)
@click.option("--worker-count", default=2, show_default=True, help="Number of prep workers")
@click.option(
    "--queue-size",
    default=None,
    help="Max items queued between prep/model/writer. Defaults to 2x worker count.",
)
@click.option("--verbose", is_flag=True, help="Print verbose output")
def main(db, embed_description, embed_review, model_name, model_type, worker_count, queue_size, verbose):
    logging.basicConfig(format=LOGGING_FORMAT, level=logging.INFO if not verbose else logging.DEBUG)

    if worker_count < 1:
        logging.error("worker-count must be at least 1")
        raise SystemExit(1)
    if not os.path.exists(db):
        logging.error(f"Input SQLite database {db} does not exist")
        raise SystemExit(1)

    with sqlite_helpers.create_connection(db) as conn:
        if not sqlite_helpers.check_input_db_tables(conn):
            logging.error(f"Input SQLite database {db} does not have the required tables")
            raise SystemExit(1)

        if not sqlite_helpers.check_output_db_tables(conn):
            logging.info(f"Output SQLite database {db} does not have the required tables. Creating them now.")
            sqlite_helpers.create_output_db_tables(conn)

    model_type = model_type.lower()
    default_qwen_model = "Qwen/Qwen3-Embedding-0.6B"
    if model_type == "qwen3":
        selected_model_name = model_name or default_qwen_model
        model = Qwen3Model(
            model_name=selected_model_name,
            max_length=8192,
        )
    else:
        logging.error(f"Unsupported model type: {model_type}")
        raise SystemExit(1)

    model.embedding_instruction = embed_description
    queue_size = queue_size or max(1, worker_count * 2)
    run_description_pipeline(db, model, worker_count, queue_size)

    model.embedding_instruction = embed_review
    run_review_pipeline(db, model, worker_count, queue_size)


if __name__ == "__main__":
    main()
