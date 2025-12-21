
import click
from qwen3_model import Qwen3Model
import sqlite_helpers
import tqdm
import logging
import os
import gc
from typing import Any, List

COLOR_DARK_GREY = "\x1b[38;5;240m"
COLOR_BOLD = "\x1b[1m"
COLOR_RESET = "\x1b[0m"
LOGGING_FORMAT = COLOR_DARK_GREY + '[%(asctime)s - %(name)s]' + COLOR_RESET + COLOR_BOLD + ' %(levelname)s:' + COLOR_RESET + ' %(message)s'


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

@click.command()
@click.option('--db', required=True, help='Path to SQLite database')
#@click.option('--output', required=True, help='Path to output database file')
@click.option('--embed-description', default='Represent a video game that is self-described as:', help='Embedding instruction for game descriptions')
@click.option('--embed-review', default='Represent a video game that a player would review as: ', help='Embedding instruction for game reviews')
@click.option('--model-name', default=None, help='Name of the embedding model to use (defaults depend on --model-type)')
@click.option('--model-type', default='qwen3', type=click.Choice(['qwen3'], case_sensitive=False), help='Embedding model family to use')
@click.option('--require-tags', is_flag=True, help='Whether a game needs to have tags in order to be embedded.')
@click.option('--single-review-doc', is_flag=True, help='Embed all reviews for an app as one chunked document (stored in review_singledocument_embeddings).')
@click.option('--verbose', is_flag=True, help='Print verbose output')
def main(db, embed_description, embed_review, model_name, model_type, require_tags, single_review_doc, verbose):
    logging.basicConfig(format = LOGGING_FORMAT, level = logging.INFO if not verbose else logging.DEBUG)
    # Load input sqlite database
    # Check output tables & create if necessary
    # Load instructor model
    # Update game descriptions
    #   Make set of all game app ids in output db description table
    #   Make set of all game app ids in input db
    #   For each game app id in input db that isn't in output db
    #     Generate embedding for game description
    # Update game reviews
    #   Same as above, but for reviews

    with sqlite_helpers.create_connection(db) as conn:
        # Load input sqlite database
        if not os.path.exists(db):
            logging.error(f"Input SQLite database {db} does not exist")
            exit(1)

        # Make sure input tables exist
        if not sqlite_helpers.check_input_db_tables(conn):
            logging.error(f"Input SQLite database {db} does not have the required tables")
            exit(1)
        
        # Check output tables & create if necessary
        if not sqlite_helpers.check_output_db_tables(conn):
            logging.info(f"Output SQLite database {db} does not have the required tables. Creating them now.")
            sqlite_helpers.create_output_db_tables(conn)
    
    # Load embedding model
    model_type = model_type.lower()
    default_qwen_model = 'Qwen/Qwen3-Embedding-0.6B'

    if model_type == 'qwen3':
        selected_model_name = model_name or default_qwen_model
        model = Qwen3Model(
            model_name = selected_model_name,

            # Estimated memory requirements
            # fp32:
            #   - 32k: (default) too much RAM
            #   - 16k: > 64 GB RAM
            #   - 8k: 16 - 23 GB RAM
            max_length = 4096, # 4k context
        )
    else:
        logging.error(f"Unsupported model type: {model_type}")
        exit(1)

    # Update game descriptions
    # Temporarily disable  --- DO NOT COMMIT!
    model.embedding_instruction = embed_description
    update_description_embeddings(db, model, require_tags)

    # Update game reviews
    model.embedding_instruction = embed_review
    if single_review_doc:
        update_review_singledocument_embeddings(db, model, require_tags)
    else:
        update_review_embeddings(db, model, require_tags)

def generate_embeddings_for_contents(
        file_contents: str,
        model: Any,
        prefix: str = "") -> List[List[float]]:
    # Tokenize the file contents in chunks based on the model's max chunk length
    tokens = model.tokenize(file_contents)
    prefix_tokens = model.tokenize(prefix)

    prefix_length = len(prefix_tokens)
    max_chunk_length = model.get_max_document_chunk_length()

    if prefix_length > max_chunk_length:
        raise Exception("Prefix is too long for model, no room for content remains.")
    
    if prefix_length > max_chunk_length / 2:
        logging.warning("Embedding prefix takes up half of available context.")
    
    max_chunk_length -= prefix_length

    # Split tokens into chunks
    all_embeddings: List[List[float]] = []
    for chunk_number, i in enumerate(range(0, len(tokens), max_chunk_length)):

        chunk = tokens[i:i + max_chunk_length]
        chunk = prefix + model.detokenize(chunk)
        
        logging.debug(f'Chunk {chunk_number} token length: {min(max_chunk_length, len(tokens) - i)} | Chunk string length: {len(chunk)} | Max chunk length: {max_chunk_length}')
        all_embeddings.append(model.generate_embedding_for_document(chunk))
    
    return all_embeddings

def update_description_embeddings(db, model, require_tags):

    with sqlite_helpers.create_connection(db) as conn:

        # Find game app ids that need embeddings
        appids_need_updating = sqlite_helpers.get_game_appids_without_description_embeddings(conn, require_tags)

        # Update embeddings
        logging.info(f"Updating {len(appids_need_updating)} description embeddings")

        bar = tqdm.tqdm(appids_need_updating, desc = "Updating description embeddings", smoothing = 0.0)
        for appid in bar:
            bar.set_postfix({'appid': appid})
            # Get description
            #description = sqlite_helpers.get_input_description_for_appid(conn, appid)

            # Get input json
            app_data = sqlite_helpers.get_json_for_appid(conn, appid)
            user_tags = sqlite_helpers.get_tags_for_appid(conn, appid)
            if len(user_tags) == 0:
                user_tags = ["Unknown"]

            app_name = app_data["name"]
            app_description = app_data["detailed_description"]
            app_platforms = [key for key, value in app_data["platforms"].items() if value]
            app_platforms = ["Unknown"] if len(app_platforms) == 0 else app_platforms

            app_genres = [x["description"] for x in app_data.get("genres", [])]
            app_genres = ["Unknown"] if len(app_genres) == 0 else app_genres

            app_categories = [x["description"] for x in app_data.get("categories", [])]
            app_categories = ["Unknown"] if len(app_categories) == 0 else app_categories

            app_publishers = app_data.get("publishers", ["Unknown"])
            app_developers = app_data.get("developers", ["Unknown"])

            description_prefix = f"""
Game Title: {app_name}
Supported Platforms: {', '.join(app_platforms)}
Game Genres: {', '.join(app_genres)}
Game Categories: {', '.join(app_categories)}
Publisher: {', '.join(app_publishers)}
Developer: {', '.join(app_developers)}
Game Tags: {', '.join(user_tags)}
Game Description:

"""

            # Generate embeddings
            embeddings = generate_embeddings_for_contents(app_description, model, prefix=description_prefix)
            # Insert embeddings
            sqlite_helpers.insert_description_embeddings(conn, appid, embeddings)
            clear_model_cache(model)

def update_review_embeddings(db, model, require_tags):

    with sqlite_helpers.create_connection(db) as conn:
        new_recommendationids = sqlite_helpers.get_recommendationids_without_embeddings(conn, require_tags)

        logging.info(f"Updating {len(new_recommendationids)} review embeddings")

        # Update reviews
        bar = tqdm.tqdm(new_recommendationids, desc = "Updating review embeddings", smoothing = 0.0)
        for recommendationid in bar:
            # Get review
            review, appid = sqlite_helpers.get_review_for_recommendationid(conn, recommendationid, include_appid=True)

            # Get input json
            app_data = sqlite_helpers.get_json_for_appid(conn, appid)
            if not app_data: continue

            user_tags = sqlite_helpers.get_tags_for_appid(conn, appid)
            if len(user_tags) == 0:
                user_tags = ["Unknown"]

            app_name = app_data["name"]
            app_platforms = [key for key, value in app_data["platforms"].items() if value]
            app_platforms = ["Unknown"] if len(app_platforms) == 0 else app_platforms
            app_description = app_data["short_description"]

            app_genres = [x["description"] for x in app_data.get("genres", [])]
            app_genres = ["Unknown"] if len(app_genres) == 0 else app_genres

            app_categories = [x["description"] for x in app_data.get("categories", [])]
            app_categories = ["Unknown"] if len(app_categories) == 0 else app_categories

            app_publishers = app_data.get("publishers", ["Unknown"])
            app_developers = app_data.get("developers", ["Unknown"])

            review_prefix = f"""
Game Title: {app_name}
Supported Platforms: {', '.join(app_platforms)}
Game Genres: {', '.join(app_genres)}
Game Categories: {', '.join(app_categories)}
Publisher: {', '.join(app_publishers)}
Developer: {', '.join(app_developers)}
Game Tags: {', '.join(user_tags)}

------

Game Description:

{app_description}

------

Game Review:

"""

            # Generate embeddings
            embeddings = generate_embeddings_for_contents(review, model, prefix=review_prefix)
            # Get appid
            appid = sqlite_helpers.get_appid_for_recommendationid(conn, recommendationid)
            # Insert embeddings
            sqlite_helpers.insert_review_embeddings(conn, recommendationid, embeddings, appid)
            clear_model_cache(model)

def _build_review_prefix(app_data: dict, user_tags: List[str]) -> str:
    app_name = app_data["name"]
    app_platforms = [key for key, value in app_data["platforms"].items() if value]
    app_platforms = ["Unknown"] if len(app_platforms) == 0 else app_platforms
    app_description = app_data["short_description"]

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
Game Tags: {', '.join(user_tags)}

------

Game Description:

{app_description}

------

Game Reviews:

"""


def update_review_singledocument_embeddings(db, model, require_tags):
    """
    Alternative review embedding strategy: embed all reviews for an app as a single document.

    The resulting (chunked) embeddings are stored in the `review_singledocument_embeddings` table.
    """
    with sqlite_helpers.create_connection(db) as conn:
        appids_need_updating = sqlite_helpers.get_appids_without_review_singledocument_embeddings(conn, require_tags)

        logging.info(f"Updating {len(appids_need_updating)} aggregated review-document embeddings")

        bar = tqdm.tqdm(appids_need_updating, desc="Updating review-document embeddings", smoothing=0.0)
        for appid in bar:
            bar.set_postfix({'appid': appid})

            app_data = sqlite_helpers.get_json_for_appid(conn, appid)
            if not app_data:
                continue

            user_tags = sqlite_helpers.get_tags_for_appid(conn, appid)
            if len(user_tags) == 0:
                user_tags = ["Unknown"]

            reviews_by_id = sqlite_helpers.get_input_reviews_for_appid(conn, appid)
            if len(reviews_by_id) == 0:
                continue

            included_reviews: List[str] = []
            for recommendationid, review_text in reviews_by_id.items():
                if not review_text:
                    continue
                included_reviews.append(f"Review {recommendationid}:\n{review_text}".strip())

            review_document = "\n\n-----\n\n".join(included_reviews)
            if len(review_document.strip()) == 0:
                continue

            review_prefix = _build_review_prefix(app_data, user_tags)
            embeddings = generate_embeddings_for_contents(review_document, model, prefix=review_prefix)
            sqlite_helpers.insert_review_singledocument_embeddings(conn, appid, embeddings, review_count=len(included_reviews))
            clear_model_cache(model)

if __name__ == '__main__':
    main()
