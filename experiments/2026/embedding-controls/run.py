"""Sequential embedding generation, with recorded templates and optional pages."""

import contextlib
import gc
import json
import logging

import click
import tqdm

import document_preparation as preparation
import embedding_provenance as provenance
from embedding_templates import game_values, load_template
from review_experiments import run_experiment, select_games
import sqlite_helpers


LOGGING_FORMAT = '[%(asctime)s - %(name)s] %(levelname)s: %(message)s'


def clear_model_cache(model):
    clear = getattr(model, 'clear_cache', None)
    clear() if callable(clear) else gc.collect()


def generate_embeddings_for_contents(file_contents, model, prefix=''):
    return [model.generate_embedding_for_document(chunk['text'])
            for chunk in preparation.prepare_document(file_contents, prefix, model)]


def prepare_legacy(app_data, tags, content, kind, model, appid, logical_id, sources=None):
    template = load_template(kind)
    values = game_values(app_data, tags)
    chunks = preparation.prepare_document(content, template.prefix(values), model)
    configuration = {'mode':kind,'chunking':preparation.ALGORITHM,'document_instruction_applied':False}
    payload = {'variables':values,'content':content,'chunks':chunks,'sources':sources or []}
    record = provenance.make_record(template,model,configuration,appid,logical_id,payload)
    return chunks, record


def embed_chunks(chunks, model):
    return [model.generate_embedding_for_document(chunk['text']) for chunk in chunks]


def update_description_embeddings(db, model, require_tags):
    with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
        appids = sorted(sqlite_helpers.get_game_appids_without_description_embeddings(conn, require_tags))
        for appid in tqdm.tqdm(appids,desc='Updating description embeddings',smoothing=0.):
            app = sqlite_helpers.get_json_for_appid(conn, appid)
            tags = sqlite_helpers.get_tags_for_appid(conn, appid)
            chunks, record = prepare_legacy(app,tags,app['detailed_description'],'description',model,appid,f'description:{appid}')
            try:
                embeddings = embed_chunks(chunks,model)
                sqlite_helpers.insert_description_embeddings(conn,appid,embeddings,provenance=record)
            finally:
                clear_model_cache(model)


def update_review_embeddings(db, model, require_tags):
    with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
        ids = sqlite_helpers.get_recommendationids_without_embeddings(conn,require_tags)
        for rid in tqdm.tqdm(ids,desc='Updating review embeddings',smoothing=0.):
            review, appid = sqlite_helpers.get_review_for_recommendationid(conn,rid,include_appid=True)
            app = sqlite_helpers.get_json_for_appid(conn,appid)
            if not app:
                raise ValueError(f'App {appid}: missing game metadata')
            tags = sqlite_helpers.get_tags_for_appid(conn,appid)
            content = review if review is not None else ''
            chunks, record = prepare_legacy(app,tags,content,'review',model,appid,f'review:{rid}',
                sources=[{'review_id':rid,'text':review}])
            try:
                embeddings = embed_chunks(chunks,model)
                sqlite_helpers.insert_review_embeddings(conn,rid,embeddings,appid,provenance=record)
            finally:
                clear_model_cache(model)


def _build_review_prefix(app_data, user_tags):
    return load_template('reviews').prefix(game_values(app_data,user_tags))


def update_review_singledocument_embeddings(db, model, require_tags):
    with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
        appids = sorted(sqlite_helpers.get_appids_without_review_singledocument_embeddings(conn,require_tags))
        for appid in tqdm.tqdm(appids,desc='Updating review-document embeddings',smoothing=0.):
            app = sqlite_helpers.get_json_for_appid(conn,appid)
            if not app:
                raise ValueError(f'App {appid}: missing game metadata')
            tags = sqlite_helpers.get_tags_for_appid(conn,appid)
            reviews = sqlite_helpers.get_input_reviews_for_appid(conn,appid)
            # Preserve the historical combined-document construction. Paging
            # has its own lossless span policy and separate result records.
            included = [(rid,text) for rid,text in reviews.items() if text]
            document = preparation.SEPARATOR.join(f'Review {rid}:\n{text}'.strip() for rid,text in included)
            if not document.strip():
                continue
            chunks, record = prepare_legacy(app,tags,document,'reviews',model,appid,f'reviews:{appid}',
                sources=[{'review_id':rid,'text':text} for rid,text in included])
            try:
                embeddings = embed_chunks(chunks,model)
                sqlite_helpers.insert_review_singledocument_embeddings(conn,appid,embeddings,len(included),provenance=record)
            finally:
                clear_model_cache(model)


@click.command()
@click.option('--db', required=True, type=click.Path(exists=True,dir_okay=False), help='Trusted SQLite database; output records are added here')
@click.option('--embed-description', default='Represent a video game that is self-described as:', help='Legacy instruction setting; Qwen document embeddings do not apply it')
@click.option('--embed-review', default='Represent a video game that a player would review as: ', help='Legacy instruction setting; Qwen document embeddings do not apply it')
@click.option('--model-name', default=None, help='Embedding model (default: Qwen/Qwen3-Embedding-0.6B)')
@click.option('--model-type', default='qwen3', type=click.Choice(['qwen3'],case_sensitive=False))
@click.option('--model-revision', help='Hugging Face model/tokenizer revision; resolved revision is recorded')
@click.option('--max-length', default=4096, show_default=True, type=click.IntRange(min=1), help='Full model context, including metadata, separators and special tokens')
@click.option('--local-files-only', is_flag=True, help='Use cached model/tokenizer files only')
@click.option('--mps-pad-multiple', type=click.IntRange(min=0), default=128, show_default=True,
              help='Bound MPS tensor shapes using masked right padding; 0 disables for diagnostics')
@click.option('--memory-log-every', type=click.IntRange(min=0), default=0, show_default=True,
              help='Log device memory after the first input and every N inputs; 0 disables')
@click.option('--require-tags', is_flag=True)
@click.option('--single-review-doc', is_flag=True, help='Legacy combined-review mode')
@click.option('--review-experiment', is_flag=True, help='Fresh individual-review control, stored separately from historical embeddings')
@click.option('--review-page-tokens', type=click.Choice([str(n) for n in preparation.PAGE_TARGETS]), help='Optional review-text token target; implies a separate experiment')
@click.option('--page-seed', type=int, multiple=True, help='Repeat for review order seeds (page-mode default: 0, 1, 2)')
@click.option('--appid', type=click.IntRange(min=1), multiple=True, help='Select an experiment game; repeat as needed')
@click.option('--cohort', 'cohort_path', type=click.Path(exists=True,dir_okay=False), help='Experiment cohort.json with frozen review IDs, or panel JSON appids')
@click.option('--limit', type=click.IntRange(min=1), help='Experiment scope: first N eligible games')
@click.option('--review-template', type=click.Path(exists=True,dir_okay=False), help='Experiment template override (default: templates/reviews.txt for both control and pages)')
@click.option('--prepare-only', is_flag=True, help='Save experiment templates and exact inputs using only tokenizer/config; no embedding weights')
@click.option('--verbose', is_flag=True)
def main(db, embed_description, embed_review, model_name, model_type, model_revision, max_length,
         local_files_only, mps_pad_multiple, memory_log_every, require_tags, single_review_doc, review_experiment, review_page_tokens,
         page_seed, appid, cohort_path, limit, review_template, prepare_only, verbose):
    logging.basicConfig(format=LOGGING_FORMAT,level=logging.DEBUG if verbose else logging.INFO)
    experiment = review_experiment or review_page_tokens is not None
    if single_review_doc and experiment:
        raise click.UsageError('--single-review-doc cannot be combined with a review experiment')
    if not experiment and (appid or cohort_path or limit or prepare_only or review_template or page_seed):
        raise click.UsageError('Experiment selection/preparation options require --review-experiment or --review-page-tokens')
    if experiment and sum((bool(appid),cohort_path is not None,limit is not None)) != 1:
        raise click.UsageError('Select exactly one experiment scope: --appid, --cohort or --limit')
    if page_seed and review_page_tokens is None:
        raise click.UsageError('--page-seed requires --review-page-tokens')
    target = int(review_page_tokens) if review_page_tokens is not None else None
    if target is not None and target >= max_length:
        raise click.UsageError('Page target must be below --max-length to leave context for the metadata and separators')
    # Importing the CLI for tests/help never loads Torch or downloads a model.
    with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
        if not sqlite_helpers.check_input_db_tables(conn):
            raise click.ClickException('Input database is missing appdetails, appreviews or gamelist')
        if experiment:
            try:
                select_games(conn,appid,cohort_path,limit,require_tags)
                load_template('reviews',review_template)
            except (ValueError,KeyError) as exc:
                raise click.ClickException(str(exc)) from exc
        sqlite_helpers.create_output_db_tables(conn)
    from qwen3_model import Qwen3Model
    model = Qwen3Model(model_name=model_name,revision=model_revision,max_length=max_length,
        load_weights=not prepare_only,local_files_only=local_files_only,
        mps_pad_multiple=mps_pad_multiple,memory_log_every=memory_log_every)
    try:
        if experiment:
            summary = run_experiment(db,model,target=target,seeds=page_seed,appids=appid,cohort_path=cohort_path,
                limit=limit,require_tags=require_tags,prepare_only=prepare_only,template_path=review_template)
            click.echo(json.dumps(summary,indent=2))
        else:
            model.embedding_instruction = embed_description
            update_description_embeddings(db,model,require_tags)
            model.embedding_instruction = embed_review
            if single_review_doc:
                update_review_singledocument_embeddings(db,model,require_tags)
            else:
                update_review_embeddings(db,model,require_tags)
    except (ValueError,KeyError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == '__main__':
    main()
