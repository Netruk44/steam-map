"""Validate and publish selected maps and their metadata snapshots."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

from shared.storage.paths import REPOSITORY, validate_destination

VIEWER = REPOSITORY / '12_plotly-map'
MARKER = '.map-assembly'
SERVING = ('index.html', 'index.css', 'index.js', 'modules', 'icons', 'data', 'datasets.json')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9_-]+', value):
        raise ValueError(f'Invalid map or bundle ID: {value!r}')
    return value


def within(root, name):
    path = (root / name).resolve()
    if root not in path.parents:
        raise ValueError(f'Path escapes bundle: {name}')
    return path


def shard(appid):
    return Path(appid[0], appid[:2], appid + '.json')


def coordinates(path):
    payload = read(path)
    xs, ys, ids = (payload[k] for k in ('xs', 'ys', 'appids'))
    if not all(isinstance(a, list) for a in (xs, ys, ids)) or len(xs) != len(ys) or len(xs) != len(ids):
        raise ValueError(f'Mismatched coordinate arrays: {path}')
    if any(type(i) is not int or i <= 0 for i in ids) or len(ids) != len(set(ids)):
        raise ValueError(f'Invalid or duplicate AppIDs: {path}')
    if any(type(v) not in (int, float) or not math.isfinite(v) for axis in (xs, ys) for v in axis):
        raise ValueError(f'Invalid coordinate values: {path}')
    return set(map(str, ids))


def load_bundle(root):
    progress_path = root / 'export-progress.json'
    if progress_path.is_file():
        progress = read(progress_path)
        if progress.get('phase') in {'preparing batch snapshots', 'projection batch'} and progress.get('status') != 'complete':
            raise ValueError(f'Projection batch did not finish this bundle: {root}')
    if (root / 'coordinate-bundle.json').is_file():
        manifest = read(root / 'coordinate-bundle.json')
        if manifest.get('version') != 1:
            raise ValueError(f'Unsupported coordinate bundle: {root}')
        maps = manifest['maps']
    else:
        if read(root / 'export.json').get('status') != 'complete':
            raise ValueError(f'Export is incomplete: {root}')
        maps = read(root / 'manifest-entries.json')
    indexed = {identifier(entry['id']): entry for entry in maps}
    if len(indexed) != len(maps):
        raise ValueError(f'Duplicate map IDs in {root}')
    return indexed


def copy_metadata(root, target, ids):
    shared = read(within(root, 'shared.json'))
    if ids - shared.keys():
        raise ValueError(f'Missing shared metadata for {len(ids - shared.keys())} AppIDs in {root}')
    # Keep the full shared snapshot so switching perspectives within it preserves metadata.
    shutil.copyfile(root / 'shared.json', target / 'shared.json')
    for appid in ids:
        relative = shard(appid)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(within(root, relative), dest)
    filters = within(root, 'filters')
    catalog = read(within(filters, 'manifest.json'))
    if catalog.get('version') != 1:
        raise ValueError(f'Unsupported filters in {root}')
    out = target / 'filters'
    out.mkdir()
    for kind in ('years', 'platforms', 'tags'):
        name = catalog['categories'][kind]['url']
        if not re.fullmatch(rf'filter-{kind}\.[a-f0-9]+\.json', name):
            raise ValueError(f'Invalid filter filename: {name}')
        for suffix in ('', '.gz', '.br'):
            source = within(filters, name + suffix)
            if not suffix or source.is_file():
                shutil.copyfile(source, out / (name + suffix))
    write(out / 'manifest.json', catalog)


def populate(config, parent, stage, html, output, archive, stack):
    entries, seen, bundles = [], set(), set()
    for bundle in config['bundles']:
        bundle_id = identifier(bundle['id'])
        if bundle_id in bundles:
            raise ValueError(f'Duplicate bundle ID: {bundle_id}')
        bundles.add(bundle_id)
        root = (parent / bundle['path']).resolve()
        if any(p and (p == root or p in root.parents or root in p.parents) for p in (output, archive)):
            raise ValueError('Bundle and output paths must be separate')
        lock = root / '.export.writer.lock'
        if lock.is_file():
            handle = stack.enter_context(lock.open('r'))
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        available = load_bundle(root)
        selected = bundle.get('maps', {name: None for name in available})
        snapshots = {}
        for name, label in selected.items():
            row = available[name]
            source = within(root, row['file'])
            metadata = within(root, row.get('data_root', 'data'))
            if metadata not in snapshots:
                data_url = f'data/{bundle_id}/snapshot-{len(snapshots)}'
                snapshots[metadata] = (data_url, set())
            data_url, ids = snapshots[metadata]
            ids.update(coordinates(source))
            site_id = f'{bundle_id}-{name}'
            if site_id in seen:
                raise ValueError(f'Duplicate site map ID: {site_id}')
            if label is not None and (not isinstance(label, str) or not label.strip()):
                raise ValueError(f'Invalid display label for {site_id}')
            seen.add(site_id)
            url = f'{data_url}/{name}.json'
            target = stage / url
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            entries.append({'id': site_id, 'label': row['label'] if label is None else label,
                            'file': './' + url, 'dataRoot': './' + data_url, 'notes': row.get('notes', '')})
            if 'description' in row:
                entries[-1]['description'] = row['description']
        for metadata, (data_url, ids) in snapshots.items():
            copy_metadata(metadata, stage / data_url, ids)
    default = config.get('default', entries[0]['id'] if entries else None)
    if default not in seen:
        raise ValueError('Select at least one map and a valid default')
    for name in SERVING[:3]:
        shutil.copyfile(html if name == 'index.html' and html else VIEWER / name, stage / name)
    for name in ('modules', 'icons'):
        shutil.copytree(VIEWER / name, stage / name)
    with (stage / 'modules/config.js').open('a') as stream:
        stream.write('\nexport const datasetManifestUrl = "./datasets.json";\n')
    write(stage / 'datasets.json', {'version': 1, 'default': default, 'datasets': entries})
    (stage / MARKER).touch()


def package(output, archive):
    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with tarfile.open(path, 'w:gz', compresslevel=6) as tar:
            for name in SERVING:
                tar.add(output / name, arcname=name)
        path.chmod(0o644)
        path.replace(archive)
    finally:
        path.unlink(missing_ok=True)


def assemble(config_path, output, html=None, archive=None):
    config_path = config_path.resolve()
    config = read(config_path)
    if config.get('version') != 1:
        raise ValueError('Unsupported assembly config version')
    output = validate_destination(output, upstream=config_path)
    if output == config_path.parent or output in config_path.parents:
        raise ValueError('Config must be outside the site output')
    if html and (output == html.resolve() or output in html.resolve().parents):
        raise ValueError('Custom HTML must be outside the site output')
    if archive:
        archive = validate_destination(archive, upstream=config_path)
        if output == archive or output in archive.parents or (html and archive == html.resolve()):
            raise ValueError('Deployment archive must be outside the site and separate from the HTML')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context(output.with_name(f'.{output.name}.assembly.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not (output / MARKER).is_file())):
            raise ValueError('Use an empty directory or an existing assembled site')
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent, prefix='.map-build-')))
        stage = tmp / 'site'
        stage.mkdir()
        populate(config, config_path.parent, stage, html, output, archive, stack)
        old = tmp / 'old'
        if output.exists():
            output.rename(old)
        try:
            stage.rename(output)
        except BaseException:
            if old.exists():
                old.rename(output)
            raise
        if archive:
            package(output, archive)
    print(f'Serve with: python3 -m http.server 8000 --directory {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--index-html', type=Path)
    parser.add_argument('--deployment-bundle', type=Path)
    args = parser.parse_args()
    assemble(args.config, args.output, args.index_html, args.deployment_bundle)
