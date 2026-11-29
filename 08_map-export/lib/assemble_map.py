"""Validate and publish selected maps and their metadata snapshots."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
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


def stage_game_detail(source, target, previous):
    """Reuse identical bytes from the published site without changing that site."""
    if previous is not None:
        try:
            existing = previous.lstat()
            if (stat.S_ISREG(existing.st_mode) and existing.st_size == source.stat().st_size
                    and previous.read_bytes() == source.read_bytes()):
                os.link(previous, target, follow_symlinks=False)
                return True
        except OSError:
            pass
    shutil.copyfile(source, target)
    return False


def copy_metadata(root, target, ids, previous=None):
    shared = read(within(root, 'shared.json'))
    if ids - shared.keys():
        raise ValueError(f'Missing shared metadata for {len(ids - shared.keys())} AppIDs in {root}')
    # Keep the full shared snapshot so switching perspectives within it preserves metadata.
    shutil.copyfile(root / 'shared.json', target / 'shared.json')
    reused = 0
    directories = {}
    previous_root = previous.resolve() if previous is not None else None
    for appid in ids:
        relative = shard(appid)
        dest = target / relative
        if dest.parent not in directories:
            dest.parent.mkdir(parents=True, exist_ok=True)
            prior_dir = (previous / relative.parent).resolve() if previous is not None else None
            directories[dest.parent] = prior_dir if prior_dir and previous_root in prior_dir.parents else None
        prior_dir = directories[dest.parent]
        reused += stage_game_detail(within(root, relative), dest,
                                    prior_dir / relative.name if prior_dir is not None else None)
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
    return reused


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


def populate(plan, stage, html, previous_site=None):
    entries, default, sources, sections = plan
    snapshots = {}
    for entry, (source, url, metadata, data_url) in zip(entries, sources):
        ids = snapshots.setdefault((metadata, data_url), set())
        map_ids = coordinates(source)
        ids.update(map_ids)
        label = re.sub(r'\s*\[[\d,]+ games?\]$', '', entry['label'])
        count = len(map_ids)
        entry['label'] = f'{label} [{count:,} {"game" if count == 1 else "games"}]'
        target = stage / url
        target.parent.mkdir(parents=True, exist_ok=True)
    for source, url, _, _ in sources:
        shutil.copyfile(source, stage / url)
    for (metadata, data_url), ids in snapshots.items():
        print(f'Preparing {len(ids):,} game details for {data_url}', flush=True)
        reused = copy_metadata(metadata, stage / data_url, ids,
                               previous_site / data_url if previous_site is not None else None)
        print(f'  Reused {reused:,}; copied {len(ids) - reused:,}', flush=True)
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


def assemble(config_path, output, html=None, archive=None, *, check_only=False):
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
        populate(plan, stage, html, previous_site=output if (output / MARKER).is_file() else None)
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
    parser.add_argument('--check', action='store_true', help='Validate the config and list map IDs without copying data')
    args = parser.parse_args()
    try:
        assemble(args.config, args.output, args.index_html, args.deployment_bundle, check_only=args.check)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f'Assembly failed: {error}\n')
