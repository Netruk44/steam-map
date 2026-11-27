"""Select the review-page template and reset incompatible derived data."""
from contextlib import ExitStack
from pathlib import Path
import sys

from tqdm import tqdm

from common import digest, meta, put, writer
from shared.embedding_contract import review_template
from shared.tokenization import TokenCounts


TEMPLATE_PATH = Path(__file__).resolve().parents[1] / 'review-template.txt'


def choose_local(path, local, stored, count, *, source='review'):
    print(f'{path} differs from the recorded {source}-page template '
          f'({digest(stored)[:12]} → {digest(local)[:12]}).', file=sys.stderr)
    if not sys.stdin.isatty():
        print('No interactive input; continuing with the recorded template.', file=sys.stderr)
        return False

    def confirm(prompt):
        print(prompt + ' [y/N] ', end='', file=sys.stderr, flush=True)
        return input().strip().lower() in ('y', 'yes')

    try:
        return confirm('Use the local template instead of the recorded template?') and confirm(
            f'This will remove {count:,} {source} page vectors and invalidate pooled {source} profiles. Continue?')
    except EOFError:
        return False


def stage_page_inputs(db, template, model):
    db.execute('CREATE TEMP TABLE next_page_inputs(id TEXT PRIMARY KEY, old_sha TEXT, document_sha TEXT, tokens INTEGER)')
    counter = TokenCounts(model, 128)
    cursor = ''
    total = db.execute('SELECT count(*) FROM pages').fetchone()[0]
    with tqdm(total=total, desc='Validate new review template', unit='page', smoothing=0) as progress:
        while True:
            rows = db.execute('SELECT id,body,document_sha FROM pages WHERE id>? ORDER BY id LIMIT 128', (cursor,)).fetchall()
            if not rows:
                break
            texts = [template.replace('{content}', row['body']) for row in rows]
            counts = counter.counts(texts, content=False)
            for row, count in zip(rows, counts):
                if not 0 < count <= model.max_length:
                    raise ValueError(f'New template: page {row["id"]} has {count} tokens (limit {model.max_length}); old vectors retained')
            db.executemany('INSERT INTO next_page_inputs VALUES (?,?,?,?)',
                           [(row['id'], row['document_sha'], digest(text), count)
                            for row, text, count in zip(rows, texts, counts)])
            cursor = rows[-1]['id']
            progress.update(len(rows))
    db.commit()


def select_template(db, run, recipe, *, tokenizer_factory):
    """Called under the packing lock, before preparing any new pages."""
    key = 'review_page_template'
    stored = review_template(db, recipe)
    local = TEMPLATE_PATH.read_bytes().decode('utf-8')
    if local == stored:
        if meta(db, key) is None:
            put(db, key, stored)
            db.commit()
        return

    with ExitStack() as locks:
        for phase in ('embedding', 'vector-cleanup', 'pooling'):
            locks.enter_context(writer(run, phase))
        count = db.execute('SELECT count(*) FROM vectors').fetchone()[0]
        prior = meta(db, 'embedding_config')
        fresh = prior is None and meta(db, key) is None and not count and not db.execute(
            'SELECT 1 FROM pages LIMIT 1').fetchone()
        if not fresh and not choose_local(TEMPLATE_PATH, local, stored, count):
            return
        if local.count('{content}') != 1:
            raise ValueError(f'{TEMPLATE_PATH} must contain exactly one {{content}} placeholder; old vectors retained')
        model = tokenizer_factory()
        if model.count_document_tokens(local.replace('{content}', '')) >= model.max_length:
            raise ValueError('Template leaves no usable embedding context; old vectors retained')
        if fresh:
            put(db, key, local)
            db.commit()
            return

        try:
            stage_page_inputs(db, local, model)
            db.execute('BEGIN IMMEDIATE')
            if db.execute('''SELECT 1 FROM pages p WHERE NOT EXISTS (
                SELECT 1 FROM next_page_inputs n WHERE n.id=p.id AND n.old_sha=p.document_sha) LIMIT 1''').fetchone():
                raise RuntimeError('Packed inputs changed during validation; rerun to switch templates')
            db.execute('''UPDATE pages SET (document_sha,input_tokens) = (
                SELECT n.document_sha,n.tokens FROM next_page_inputs n WHERE n.id=pages.id)''')
            db.execute('DELETE FROM profile_inputs')
            db.execute('DELETE FROM profiles')
            db.execute('DELETE FROM vectors')
            db.execute("DELETE FROM meta WHERE key='pooling_config'")
            put(db, 'pooling_status', 'pending')
            put(db, 'embedding_status', 'pending')
            put(db, key, local)
            if prior is not None:
                put(db, 'embedding_config', {**prior, 'recipe': {**prior['recipe'], 'template_text': local}})
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.execute('DROP TABLE IF EXISTS temp.next_page_inputs')
