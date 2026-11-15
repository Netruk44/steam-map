"""Versioned text templates; field values are data, never executable expressions."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from string import Formatter


TEMPLATES = Path(__file__).resolve().parent / 'templates'
FIELDS = {'app_name', 'platforms', 'genres', 'categories', 'publishers', 'developers',
          'tags', 'short_description', 'content'}


@dataclass(frozen=True)
class DocumentTemplate:
    name: str
    text: str

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode('utf-8')).hexdigest()

    def prefix(self, values):
        return self.text.format_map({**values, 'content': ''})


def load_template(kind, path=None):
    path = Path(path) if path else TEMPLATES / (kind + '.txt')
    text = path.read_text(encoding='utf-8')
    # Editors keep a final newline in these files; it is not part of the
    # historical prefix or an extra newline appended to every review chunk.
    if text.endswith('{content}\n'):
        text = text[:-1]
    parsed = list(Formatter().parse(text))
    fields = [name for _, name, _, _ in parsed if name is not None]
    if fields.count('content') != 1 or not text.endswith('{content}'):
        raise ValueError('Template must end with exactly one {content} field')
    if set(fields) - FIELDS or any(spec or conversion for _, _, spec, conversion in parsed):
        raise ValueError('Template supports only plain named fields: ' + ', '.join(sorted(FIELDS)))
    return DocumentTemplate(path.name, text)


def game_values(app_data, user_tags):
    def joined(values):
        return ', '.join(values or ['Unknown'])
    return {
        'app_name': app_data['name'],
        'platforms': joined([key for key, supported in app_data['platforms'].items() if supported]),
        'genres': joined([item['description'] for item in app_data.get('genres', [])]),
        'categories': joined([item['description'] for item in app_data.get('categories', [])]),
        # Preserve the existing distinction between missing and empty lists.
        'publishers': ', '.join(app_data.get('publishers', ['Unknown'])),
        'developers': ', '.join(app_data.get('developers', ['Unknown'])),
        'tags': joined(user_tags),
        'short_description': app_data.get('short_description', ''),
    }
