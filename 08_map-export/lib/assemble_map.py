"""Validate and publish selected maps and their metadata snapshots."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import hashlib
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


def copy_metadata(root, target, ids, *, keep_details=False):
    shared = read(within(root, 'shared.json'))
    if ids - shared.keys():
        raise ValueError(f'Missing shared metadata for {len(ids - shared.keys())} AppIDs in {root}')
    shutil.copyfile(root / 'shared.json', target / 'shared.json')
    if not keep_details:
        directories = set()
        for appid in ids:
            relative = shard(appid)
            dest = target / relative
            if dest.parent not in directories:
                dest.parent.mkdir(parents=True, exist_ok=True)
                directories.add(dest.parent)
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


def plan_assembly(config, parent, output, archive, stack):
    entries, seen, bundles = [], set(), set()
    sources, snapshots = [], {}
    sections = config.get('sections', [])
    if not isinstance(sections, list):
        raise ValueError('Assembly sections must be a list of id/label objects')
    section_ids = set()
    nested = []
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError('Assembly sections must be id/label objects')
        section_id = identifier(section.get('id'))
        if section_id in section_ids:
            raise ValueError(f'Duplicate section ID: {section_id}')
        if not isinstance(section.get('label'), str) or not section['label'].strip():
            raise ValueError(f'Section {section_id!r} requires a nonempty label')
        section_ids.add(section_id)
        if 'bundles' in section:
            children = section['bundles']
            if not isinstance(children, list) or not children:
                raise ValueError(f'Section {section_id!r} requires a nonempty bundles list')
            nested.extend((bundle, section_id) for bundle in children)
    configured = config.get('bundles', [])
    if not isinstance(configured, list):
        raise ValueError('Assembly bundles must be a list')
    if not nested and not configured:
        raise ValueError('Define bundles at the top level or inside sections')
    for bundle, enclosing_section in [*nested, *((bundle, None) for bundle in configured)]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get('path'), str) or not bundle['path'].strip():
            raise ValueError('Each bundle requires an id and a nonempty path')
        bundle_id = identifier(bundle.get('id'))
        if enclosing_section is not None:
            if 'section' in bundle:
                raise ValueError(f'Nested bundle {bundle_id!r} inherits its section; remove its section field')
            bundle_id = f'{enclosing_section}-{bundle_id}'
        if bundle_id in bundles:
            raise ValueError(f'Duplicate bundle ID: {bundle_id}')
        bundles.add(bundle_id)
        section = enclosing_section if enclosing_section is not None else bundle.get('section')
        if section is not None and (not isinstance(section, str) or section not in section_ids):
            raise ValueError(f'Bundle {bundle_id!r} references unknown section {section!r}')
        root = (parent / bundle['path']).resolve()
        if any(p and (p == root or p in root.parents or root in p.parents) for p in (output, archive)):
            raise ValueError('Bundle and output paths must be separate')
        lock = root / '.export.writer.lock'
        if lock.is_file():
            handle = stack.enter_context(lock.open('r'))
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        try:
            available = load_bundle(root)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f'Cannot read bundle {bundle_id!r} at {root}: {error}') from None
        selected = bundle.get('maps', {name: None for name in available})
        if not isinstance(selected, dict):
            raise ValueError(f'Bundle {bundle_id!r}: maps must be an object mapping map IDs to labels or null')
        for name, label in selected.items():
            if name not in available:
                raise ValueError(f'Bundle {bundle_id!r} has no map {name!r}. Available map IDs: {", ".join(available) or "(none)"}')
            row = available[name]
            source = within(root, row['file'])
            metadata = within(root, row.get('data_root', 'data'))
            key = (bundle_id, metadata)
            if key not in snapshots:
                snapshots[key] = f'data/{bundle_id}/snapshot-{sum(k[0] == bundle_id for k in snapshots)}'
            data_url = snapshots[key]
            site_id = f'{bundle_id}-{name}'
            if site_id in seen:
                raise ValueError(f'Duplicate site map ID: {site_id}')
            if label is not None and (not isinstance(label, str) or not label.strip()):
                raise ValueError(f'Invalid display label for {site_id}')
            seen.add(site_id)
            url = f'{data_url}/{name}.json'
            sources.append((source, url, metadata, data_url))
            entries.append({'id': site_id, 'label': row['label'] if label is None else label,
                            'file': './' + url, 'dataRoot': './' + data_url, 'notes': row.get('notes', '')})
            if section is not None:
                entries[-1]['section'] = section
            if 'description' in row:
                entries[-1]['description'] = row['description']
    if not entries:
        raise ValueError('No maps selected. Check the bundle manifests and maps selections.')
    default = config.get('default', entries[0]['id'])
    if not isinstance(default, str) or default not in seen:
        raise ValueError(f'Unknown default {default!r}. Use <section-id>-<bundle-id>-<map-id> for nested bundles, '
                         '<bundle-id>-<map-id> for top-level bundles, or omit default. '
                         f'Selected IDs: {", ".join(entry["id"] for entry in entries)}')
    for source, _, metadata, _ in sources:
        for required in (source, metadata / 'shared.json', metadata / 'filters/manifest.json'):
            if not required.is_file():
                raise ValueError(f'Missing bundle input: {required}')
    return entries, default, sources, sections


CACHE = '.assembly-inputs.json'


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_signatures(sources):
    maps, snapshots = {}, {}
    for source, url, metadata, data_url in sources:
        maps[url] = file_digest(source)
        if data_url in snapshots:
            continue
        detail = within(metadata, 'game-details-fingerprint.json')
        fingerprint = read(detail) if detail.is_file() else {}
        detail_sha = fingerprint.get('sha256') if fingerprint.get('version') == 1 else None
        if detail_sha is not None and (not isinstance(detail_sha, str) or not re.fullmatch(r'[a-f0-9]{64}', detail_sha)):
            raise ValueError(f'Invalid game-detail fingerprint: {detail}')
        files = [within(metadata, 'shared.json')]
        filters = within(metadata, 'filters')
        manifest = within(filters, 'manifest.json')
        files.append(manifest)
        for kind, entry in read(manifest)['categories'].items():
            name = entry['url']
            if kind not in ('years', 'platforms', 'tags') or not re.fullmatch(rf'filter-{kind}\.[a-f0-9]+\.json', name):
                raise ValueError(f'Invalid filter filename: {name}')
            for suffix in ('', '.gz', '.br'):
                path = within(filters, name + suffix)
                if not suffix or path.is_file():
                    files.append(path)
        snapshots[data_url] = {'details': detail_sha, 'files': {
            str(path.relative_to(metadata)): file_digest(path) for path in files}}
    return {'version': 1, 'maps': maps, 'snapshots': snapshots}


def viewer_only_matches(inputs, prior, *, trust_unfingerprinted=False):
    if not prior or inputs['maps'] != prior.get('maps'):
        return False
    prior_snapshots = {key: {k: v for k, v in item.items() if k != 'members'}
                       for key, item in prior['snapshots'].items()}
    if inputs['snapshots'] != prior_snapshots:
        return False
    return trust_unfingerprinted or all(item['details'] for item in inputs['snapshots'].values())


def populate_data(plan, stage, inputs, prior=None):
    entries, _, sources, _ = plan
    snapshots = {}
    counts = {}
    kept = []
    for source, url, metadata, data_url in sources:
        ids = snapshots.setdefault((metadata, data_url), set())
        map_ids = coordinates(source)
        ids.update(map_ids)
        counts[url] = len(map_ids)
        target = stage / url
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for (metadata, data_url), ids in snapshots.items():
        current = inputs['snapshots'][data_url]
        current['members'] = hashlib.sha256(','.join(sorted(ids)).encode()).hexdigest()
        previous = (prior or {}).get('snapshots', {}).get(data_url, {})
        keep = bool(current['details'] and all(current[key] == previous.get(key)
                                               for key in ('details', 'members')))
        print(f'{"Keeping" if keep else "Copying"} {len(ids):,} game details for {data_url}', flush=True)
        copy_metadata(metadata, stage / data_url, ids, keep_details=keep)
        if keep:
            kept.append(data_url)
    inputs['counts'] = counts
    return kept


def populate_viewer(plan, stage, html, counts):
    entries, default, sources, sections = plan
    for entry, (_, url, _, _) in zip(entries, sources):
        label = re.sub(r'\s*\[[\d,]+ games?\]$', '', entry['label'])
        count = counts[url]
        entry['label'] = f'{label} [{count:,} {"game" if count == 1 else "games"}]'
    for name in SERVING[:3]:
        shutil.copyfile(html if name == 'index.html' and html else VIEWER / name, stage / name)
    for name in ('modules', 'icons'):
        shutil.copytree(VIEWER / name, stage / name)
    with (stage / 'modules/config.js').open('a') as stream:
        stream.write('\nexport const datasetManifestUrl = "./datasets.json";\n')
    manifest = {'version': 1, 'default': default, 'datasets': entries}
    if sections:
        manifest['sections'] = [{key: section[key] for key in ('id', 'label')} for section in sections]
    write(stage / 'datasets.json', manifest)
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


def publish_viewer(stage, output, backup):
    backup.mkdir()
    moved, replaced = [], []
    try:
        for name in (*SERVING[:5], 'datasets.json'):
            target = output / name
            if target.exists():
                if target.is_dir():
                    target.rename(backup / name)
                    moved.append(name)
                else:
                    shutil.copyfile(target, backup / name)
                    moved.append(name)
            (stage / name).replace(target)
            replaced.append(name)
    except BaseException:
        for name in reversed(replaced):
            (output / name).rename(stage / name)
        for name in reversed(moved):
            (backup / name).replace(output / name)
        raise


def publish_site(stage, output, old, kept):
    moved = []
    if output.exists():
        output.rename(old)
    try:
        for data_url in kept:
            for directory in (old / data_url).iterdir():
                if directory.name.isdecimal() and directory.is_dir() and not directory.is_symlink():
                    target = stage / data_url / directory.name
                    directory.rename(target)
                    moved.append((directory, target))
        stage.rename(output)
    except BaseException:
        for source, target in reversed(moved):
            target.rename(source)
        if old.exists():
            old.rename(output)
        raise


def assemble(config_path, output, html=None, archive=None, *, check_only=False, viewer_only=False, full=False):
    config_path = config_path.resolve()
    config = read(config_path)
    if not isinstance(config, dict) or config.get('version') != 1:
        raise ValueError('Unsupported assembly config version')
    output = validate_destination(output, upstream=config_path)
    if output == config_path.parent or output in config_path.parents:
        raise ValueError('Config must be outside the site output')
    if html and not html.is_file():
        raise ValueError(f'Custom HTML file does not exist: {html}')
    if html and (output == html.resolve() or output in html.resolve().parents):
        raise ValueError('Custom HTML must be outside the site output')
    if archive:
        archive = validate_destination(archive, upstream=config_path)
        if output == archive or output in archive.parents or (html and archive == html.resolve()):
            raise ValueError('Deployment archive must be outside the site and separate from the HTML')
    with ExitStack() as stack:
        plan = plan_assembly(config, config_path.parent, output, archive, stack)
        entries, default, _, _ = plan
        print(f'Validated {len(entries)} maps; default: {default}', flush=True)
        if check_only:
            for entry in entries:
                print(f'{entry["id"]}: {entry["label"]}')
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context(output.with_name(f'.{output.name}.assembly.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not (output / MARKER).is_file())):
            raise ValueError('Use an empty directory or an existing assembled site')
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent, prefix='.map-build-')))
        stage = tmp / 'site'
        stage.mkdir()
        inputs = input_signatures(plan[2])
        prior = read(output / CACHE) if not full and (output / CACHE).is_file() else None
        if prior and prior.get('version') != inputs['version']:
            prior = None
        if prior:
            if any(not (output / path).is_file() for path in prior['maps']) or any(
                    not (output / path / 'shared.json').is_file() for path in prior['snapshots']):
                prior = None
        fast = viewer_only_matches(inputs, prior, trust_unfingerprinted=viewer_only)
        if viewer_only and not fast:
            raise ValueError('Viewer-only update requires a prior build with the same map inputs')
        if fast:
            print('Map inputs unchanged; updating viewer only', flush=True)
            populate_viewer(plan, stage, html, prior['counts'])
            publish_viewer(stage, output, tmp / 'viewer-backup')
        else:
            kept = populate_data(plan, stage, inputs, prior)
            populate_viewer(plan, stage, html, inputs['counts'])
            write(stage / CACHE, inputs)
            publish_site(stage, output, tmp / 'old', kept)
        if archive:
            package(output, archive)
    print(f'Serve with: python3 -m http.server 8000 --directory {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--index-html', type=Path)
    parser.add_argument('--deployment-bundle', type=Path)
    parser.add_argument('--check', action='store_true', help='Validate the config and list map IDs without copying data')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--viewer-only', action='store_true', help='Update viewer only; trust unchanged legacy game details')
    mode.add_argument('--full', action='store_true', help='Rebuild all files, bypassing reuse')
    args = parser.parse_args()
    try:
        assemble(args.config, args.output, args.index_html, args.deployment_bundle, check_only=args.check, viewer_only=args.viewer_only, full=args.full)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f'Assembly failed: {error}\n')
