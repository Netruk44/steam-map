"""Source identity and storage contract for current store-description vectors."""
import hashlib
from html.parser import HTMLParser
import json
import re


TEMPLATE = '\nGame Description:\n\n{content}'
STORE_SCHEMA = '''CREATE TABLE IF NOT EXISTS store_vectors (
 appid INTEGER PRIMARY KEY, source_sha TEXT NOT NULL, document_sha TEXT NOT NULL,
 text TEXT NOT NULL, input_tokens INTEGER NOT NULL, recipe_sha TEXT NOT NULL,
 dimension INTEGER NOT NULL, vector BLOB NOT NULL, sha TEXT NOT NULL);
'''


def ensure_store_schema(db):
    from shared.storage.database import Connection
    # The adapter deliberately translates table references, not arbitrary DDL.
    name = 'rp_store_vectors' if isinstance(db, Connection) else 'store_vectors'
    db.execute(STORE_SCHEMA.replace('store_vectors', name, 1))


def ensure_store_page_schema(db):
    """Add independent page, vector and profile banks without rewriting legacy data."""
    from shared.storage.database import Connection
    prefix = 'rp_' if isinstance(db, Connection) else ''
    schemas = {
        'store_page_sources': 'appid INTEGER PRIMARY KEY, source_sha TEXT NOT NULL',
        'store_pages': 'id TEXT PRIMARY KEY, appid INTEGER NOT NULL, number INTEGER NOT NULL, '
                       'body TEXT NOT NULL, tokens INTEGER NOT NULL, input_tokens INTEGER NOT NULL, '
                       'document_sha TEXT NOT NULL',
        'store_page_vectors': 'document_sha TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL, sha TEXT NOT NULL',
        'store_profiles': 'appid INTEGER PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL, sha TEXT NOT NULL',
        'store_profile_inputs': 'appid INTEGER PRIMARY KEY, signature TEXT NOT NULL, embedded_pages INTEGER NOT NULL, '
                                'total_pages INTEGER NOT NULL, source_tokens INTEGER NOT NULL',
    }
    for table, schema in schemas.items():
        db.execute(f'CREATE TABLE IF NOT EXISTS "{prefix}{table}" ({schema})')
    for column in ('appid', 'document_sha'):
        db.execute(f'CREATE INDEX IF NOT EXISTS "{prefix}store_pages_{column}" ON "{prefix}store_pages" ({column})')


class DescriptionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.hidden += 1
        if tag in ('br', 'p', 'div', 'li', 'h1', 'h2', 'h3', 'h4', 'tr'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.hidden = max(0, self.hidden - 1)
        if tag in ('p', 'div', 'li', 'h1', 'h2', 'h3', 'h4', 'tr'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def description_text(details):
    """Prefer the full Steam description, falling back to its shorter fields."""
    if isinstance(details, str):
        details = json.loads(details)
    for field in ('detailed_description', 'about_the_game', 'short_description'):
        value = details.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        parser = DescriptionParser()
        parser.feed(value)
        parser.close()
        lines = [re.sub(r'\s+', ' ', line).strip() for line in ''.join(parser.parts).splitlines()]
        text = '\n'.join(line for line in lines if line)
        if text:
            return text
    return ''


def checksum(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def recipe_sha(config):
    return checksum(json.dumps(config['recipe'], sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


def current_store(row, details, config):
    """Stale descriptions never become current merely because a row exists."""
    if row is None or config is None:
        return False
    text = description_text(details)
    return bool(text and row['source_sha'] == checksum(text)
                and row['recipe_sha'] == recipe_sha(config))
