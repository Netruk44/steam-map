"""Verify grouped-page experiments without presenting pages as original reviews."""

import hashlib
import json
from string import Formatter

import numpy as np

from import_experiment import canonical, digest
import neighbors
import pooling
import sqlite_helpers


SEPARATOR = '\n\n-----\n\n'
PAGE_TARGETS = (512, 1024, 2048, 4096, 8192)


MPS_MEMORY_POLICY = {'mps_allocator_cleanup':'Synchronize and release after every forward',
    'mps_padding':'Masked right padding; last real token pooled; capped at configured context',
    'mps_padding_multiple':128,'use_cache':False}


def recipe_for_pages(conn, recipe_id, baseline, execution_reference_id=None):
    row = conn.execute('''SELECT r.template_id,t.template_text,r.model_json,r.configuration_json
        FROM embedding_recipes r JOIN embedding_templates t USING(template_id) WHERE recipe_id=?''', (recipe_id,)).fetchone()
    if row is None:
        raise ValueError('Page recipe not found')
    template_id, text, model_json, configuration_json = row
    model, configuration = json.loads(model_json), json.loads(configuration_json)
    recipe = {'template_id':template_id, 'model':model, 'configuration':configuration}
    if hashlib.sha256(text.encode()).hexdigest() != template_id or digest(recipe) != recipe_id:
        raise ValueError('Page recipe/template checksum mismatch')
    if (configuration.get('mode') != 'review_pages'
            or configuration.get('target_review_text_tokens') not in PAGE_TARGETS
            or type(configuration.get('order_seed')) is not int):
        raise ValueError('Expected a seeded grouped review-page recipe')
    for _, field, spec, conversion in Formatter().parse(text):
        if field is not None and (spec or conversion or not field.isidentifier()):
            raise ValueError('Page template has unsupported field expressions')
    if text != baseline['template_text']:
        raise ValueError('Page template/model must match the recorded individual-review baseline')
    reference = None
    if model != baseline['model']:
        if execution_reference_id is None:
            raise ValueError('Page template/model must match the recorded individual-review baseline')
        reference = recipe_for_pages(conn,execution_reference_id,baseline)
        non_execution = lambda value:{key:item for key,item in value.items() if key not in ('implementation_sha256','inference_policy')}
        if (non_execution(model) != non_execution(baseline['model'])
                or baseline['model'].get('inference_policy') is not None
                or model.get('inference_policy') != MPS_MEMORY_POLICY
                or reference['configuration'] != configuration):
            raise ValueError('Execution reference allows only the recorded MPS memory policy with identical model/template/preparation and page settings')
    changing = {'mode', 'target_review_text_tokens', 'order_seed'}
    fixed = lambda cfg:{key:value for key,value in cfg.items() if key not in changing}
    if fixed(configuration) != fixed(baseline['configuration']):
        raise ValueError('Page preparation settings/fingerprints differ from the baseline')
    if (configuration.get('algorithm') != 'whole-review-greedy; sentence-first-oversize; character-fallback; v1'
            or configuration.get('review_framing') != 'Raw source spans; separator '+repr(SEPARATOR)+'; review IDs are provenance only'):
        raise ValueError('Unsupported page packing/framing policy')
    result = {**recipe, 'recipe_id':recipe_id, 'template_text':text}
    if reference is not None:
        result['execution_reference'] = reference
    return result


def audit_execution_vectors(candidate, reference):
    if candidate['pages'] != reference['pages']:
        raise ValueError('Execution audit requires identical saved page inputs, spans and token counts')
    a,b = candidate['vectors'],reference['vectors']
    if a.shape != b.shape:
        raise ValueError('Execution audit vector dimensions differ')
    cosines = np.clip(np.einsum('ij,ij->i',neighbors.unit_vectors(a),neighbors.unit_vectors(b),optimize=False),-1,1)
    differences = np.max(np.abs(a.astype(float)-b.astype(float)),axis=1)
    if cosines.min() < .99999 or differences.max() > 1e-4:
        raise ValueError('Execution-policy vector parity threshold failed')
    return {'status':'audited_execution_variant','page_count':len(a),'minimum_cosine':float(cosines.min()),
        'maximum_component_difference':float(differences.max()),'thresholds':{'minimum_cosine':.99999,'maximum_component_difference':1e-4},
        'reference_batch_id':reference['batch_id'],'candidate_batch_id':candidate['batch_id'],
        'reference_embeddings_sha256':reference['input_embeddings_sha256'],'candidate_embeddings_sha256':candidate['input_embeddings_sha256'],
        'page_inputs_identical':True,
        'note':'Exact-input numerical parity evidence for recorded execution-policy variants; not identical generation provenance or semantic accuracy'}


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'Invalid page {name}')
    return value


def load_page_batch(conn, recipe, frozen_game, expected_source, dimensions):
    appid = frozen_game['appid']
    rows = list(conn.execute('''SELECT batch_id,source_json,document_count FROM embedding_batches
        WHERE recipe_id=? AND appid=? AND status='complete' ORDER BY batch_id''', (recipe['recipe_id'], appid)))
    if len(rows) != 1:
        raise ValueError(f'App {appid}: expected exactly one completed page batch; found {len(rows)}')
    batch_id, source_json, document_count = rows[0]
    source = json.loads(source_json)
    if source != expected_source:
        raise ValueError(f'App {appid}: page source snapshot differs from individual-review baseline')
    ids = [item['review_id'] for item in source['reviews']]
    if ids != frozen_game['review_ids']:
        raise ValueError('Page source IDs differ from frozen cohort')
    originals = {item['review_id']:item['text'] if item['text'] is not None else '' for item in source['reviews']}
    current = dict(conn.execute('SELECT recommendationid,review FROM appreviews WHERE appid=?', (appid,)))
    if any(rid not in current or current[rid] != item['text'] for rid,item in zip(ids,source['reviews'])):
        raise ValueError('Page evidence text differs from saved generation source')
    records = list(conn.execute('''SELECT input_id,recipe_id,appid,logical_id,input_json,embedding,embedding_sha256,dimensions
        FROM embedding_inputs WHERE batch_id=?''', (batch_id,)))
    if len(records) != document_count or not records:
        raise ValueError('Page batch document count mismatch')
    pages, vectors, input_checksums = [], [], []
    for input_id, recipe_id, input_appid, logical, raw, blob, checksum, width in records:
        page = json.loads(raw)
        index = integer(page['page_index'], 'index')
        if (recipe_id != recipe['recipe_id'] or input_appid != appid or logical != f'page:{index}'
                or input_id != digest([batch_id,logical,canonical(page)])):
            raise ValueError('Page input identity mismatch')
        if blob is None or hashlib.sha256(blob).hexdigest() != checksum:
            raise ValueError('Page embedding checksum mismatch')
        vector = sqlite_helpers.decode_embedding(blob, f'Page app {appid}, index {index}', dimensions)
        if vector.shape != (1, dimensions) or width != dimensions:
            raise ValueError('Expected exactly one matching-width vector per page')
        input_count = integer(page['input_token_count'], 'input token count', 1)
        if input_count > recipe['model']['max_length']:
            raise ValueError('Page input exceeds model context')
        integer(page['body_token_count'], 'body token count')
        integer(page['prefix_token_count'], 'prefix token count')
        weight = integer(page['review_text_token_count'], 'review-text token count')
        spans = page['spans']
        if not isinstance(spans,list) or not spans:
            raise ValueError('Page has no source spans')
        texts, token_total, page_ids = [], 0, set()
        for span in spans:
            rid = span['review_id']
            if rid not in originals or not isinstance(originals[rid],str):
                raise ValueError('Page references an unknown/non-text source review')
            start, end = integer(span['source_start'],'span start'), integer(span['source_end'],'span end')
            if end < start or end > len(originals[rid]) or end == start and originals[rid]:
                raise ValueError('Page source span is outside its review')
            if span['source_text_sha256'] != hashlib.sha256(originals[rid].encode()).hexdigest():
                raise ValueError('Page source-text checksum mismatch')
            token_total += integer(span['text_token_count'],'span token count')
            page_ids.add(rid)
            texts.append(originals[rid][start:end])
        if (page['body'] != SEPARATOR.join(texts)
                or page['text'] != recipe['template_text'].format_map({**source['variables'],'content':page['body']})):
            raise ValueError('Rendered page differs from its source spans/template')
        if (weight != token_total or weight > recipe['configuration']['target_review_text_tokens']
                or type(page['review_count']) is not int or page['review_count'] != len(page_ids)):
            raise ValueError('Page review count or token-weight arithmetic mismatch')
        pages.append(page); vectors.append(vector[0]); input_checksums.append([input_id,checksum])
    order = sorted(range(len(pages)), key=lambda index:pages[index]['page_index'])
    pages, vectors, input_checksums = ([values[index] for index in order] for values in (pages,vectors,input_checksums))
    if [page['page_index'] for page in pages] != list(range(len(pages))):
        raise ValueError('Page indices are not contiguous and unique')
    if digest([recipe['recipe_id'],appid,source,pages]) != batch_id:
        raise ValueError('Page batch checksum mismatch')
    coverage = {rid:[] for rid in ids}
    for page in pages:
        for span in page['spans']:
            coverage[span['review_id']].append((span['source_start'],span['source_end']))
    for rid, spans in coverage.items():
        position = 0
        for start,end in spans:
            if start != position:
                raise ValueError('Page source coverage has a gap, overlap or reordered span')
            position = end
        if not spans or position != len(originals[rid]) or not originals[rid] and spans != [(0,0)]:
            raise ValueError('Page source coverage is incomplete')
    vectors = np.asarray(vectors,dtype=np.float32)
    neighbors.unit_vectors(vectors)  # Reject zero/non-finite directions before analysis.
    return {'batch_id':batch_id, 'pages':pages, 'vectors':vectors,
        'input_embeddings_sha256':digest({'recipe_id':recipe['recipe_id'],'batch_id':batch_id,'inputs':input_checksums}),
        'split_review_count':sum(len(spans)>1 for spans in coverage.values())}


def weighted_mean(vectors, weights):
    vectors = neighbors.unit_vectors(vectors)
    weights = np.asarray(weights,dtype=float)
    if weights.shape != (len(vectors),) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Token pooling needs finite nonnegative weights and positive total text weight')
    return pooling.normalize(np.einsum('i,ij->j',weights,vectors,optimize=False),'Text-token weighted game mean')


def review_allocations(pages, labels, review_ids, k):
    """Fractional source-review membership, NOT reconstructed review embeddings."""
    positions = {rid:index for index,rid in enumerate(review_ids)}
    values = np.zeros((len(review_ids),k),dtype=float)
    for page,label in zip(pages,labels):
        for span in page['spans']:
            values[positions[span['review_id']],label] += span['text_token_count']
    totals = values.sum(axis=1)
    valid = totals > 0
    values[valid] /= totals[valid,None]
    return values, valid


def allocation_overlap(left, right, valid):
    """Best label-matched shared source mass; unadjusted descriptive overlap."""
    from scipy.optimize import linear_sum_assignment
    if left.shape != right.shape or left.ndim != 2 or valid.shape != (len(left),):
        raise ValueError('Source allocation comparisons require matching reviews and cuts')
    if not np.any(valid):
        return None
    a,b = left[valid],right[valid]
    overlaps = np.asarray([[np.minimum(a[:,i],b[:,j]).mean() for j in range(b.shape[1])] for i in range(a.shape[1])])
    rows,columns = linear_sum_assignment(-overlaps)
    return {'matched_source_mass':float(overlaps[rows,columns].sum()),'source_review_count':int(valid.sum()),
        'cluster_matching':[[int(i),int(j)] for i,j in zip(rows,columns)]}
