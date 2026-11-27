#!/usr/bin/env python3
"""Inspect durable stage status; optionally export unresolved source evidence."""
import argparse
from pathlib import Path
import json
from common import connect, dumps, meta, population, primary_tables, table_exists


def status(run, output=None, limit=50):
    with connect(run, readonly=True, allow_source_sync=True) as db:
        db.execute('BEGIN')
        review_table, segment_table = primary_tables(db)
        counts = population(db)
        values = {name: meta(db, name + '_status', 'not started') for name in ['snapshot', 'source_sync', 'preflight', 'segmentation', 'resolve', 'inputs', 'compression_inputs', 'packing', 'vector_cleanup', 'embedding', 'pooling']}
        values['token_density_policy']=meta(db,'token_density_policy')
        values['token_density_inputs']=meta(db,'token_density_inputs_status','not started')
        values['last_token_density_checks']=meta(db,'token_density_inputs_counts')
        values['compression_policy']=meta(db,'compression_policy')
        values['last_compression_checks']=meta(db,'compression_inputs_counts')
        values['last_vector_cleanup'] = meta(db, 'vector_cleanup_counts')
        if table_exists(db, 'store_vectors'):
            values['store_embedding'] = meta(db, 'store-embedding_status', 'not started')
            values['store_vectors_cached'] = db.execute('SELECT COUNT(*) FROM store_vectors').fetchone()[0]
            values['last_store_embedding'] = meta(db, 'store_embedding_counts')
        if table_exists(db, 'store_pages'):
            values.update(store_packing=meta(db, 'store_packing_status', 'not started'),
                          store_embedding=meta(db, 'store-embedding_status', 'not started'),
                          store_pooling=meta(db, 'store_pooling_status', 'not started'),
                          last_store_packing=meta(db, 'store_packing_counts'),
                          store_pages=db.execute('SELECT count(*) FROM store_pages').fetchone()[0],
                          store_profiles=db.execute('SELECT count(*) FROM store_profiles').fetchone()[0],
                          pending_store_inputs=db.execute('''SELECT count(DISTINCT p.document_sha) FROM store_pages p
                            LEFT JOIN store_page_vectors v USING(document_sha) WHERE v.document_sha IS NULL''').fetchone()[0])
        values.update(source_revision=meta(db, 'source_revision'), quarantine_revision=meta(db,'quarantine_revision',0), last_source_sync=meta(db, 'source_sync_summary'), **counts)
        values.update(games=db.execute('SELECT COUNT(*) FROM games').fetchone()[0],
                      reviews=db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],
                      segmentation_outcomes=dict(db.execute(f'SELECT outcome,COUNT(*) FROM {segment_table} GROUP BY outcome')),
                      packed_games=db.execute('SELECT COUNT(*) FROM packed_games').fetchone()[0],
                      pages=db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],
                      unique_vectors=db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],
                      profiles=db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0])
        active=meta(db,'input_policy')
        if active:
            values['input_policy']={'id':active['id'],'sha':active['sha'],'application':active['config']['application']}
            values['last_input_checks']=meta(db,'inputs_counts')
            values['current_sanitized_reviews']=db.execute('SELECT COUNT(*) FROM review_input_transforms t JOIN primary_reviews r ON t.review_id=r.id AND t.source_sha=r.sha WHERE t.policy_sha=?',(active['sha'],)).fetchone()[0]
        values['current_page_inputs'] = db.execute('SELECT COUNT(DISTINCT document_sha) FROM pages').fetchone()[0]
        values['embedded_current_inputs'] = db.execute('SELECT COUNT(*) FROM vectors v WHERE EXISTS(SELECT 1 FROM pages p WHERE p.document_sha=v.document_sha)').fetchone()[0]
        values['pending_page_inputs'] = values['current_page_inputs'] - values['embedded_current_inputs']
        values['pending_segmentation_reviews'] = counts['primary_reviews'] - sum(values['segmentation_outcomes'].values())
        if table_exists(db,'profile_inputs'):
            values['profile_coverage_at_last_pool'] = dict(db.execute("SELECT CASE WHEN embedded_pages<total_pages THEN 'partial_games' ELSE 'all_current_pages_embedded_games' END,COUNT(*) FROM profile_inputs GROUP BY 1"))
        for phase in ['segmentation','resolve','packing','embedding']:
            history = meta(db,phase+'_execution_history',[])
            values[phase+'_last_execution'] = history[-1] if history else None
        if table_exists(db,'review_history'):
            values['archived_review_versions'] = db.execute('SELECT COUNT(*) FROM review_history').fetchone()[0]
        print(json.dumps(values, indent=2))
        if output:
            query = f"SELECT r.*,s.offsets,s.outcome,s.data FROM {review_table} r JOIN segments s ON s.review_id=r.id WHERE s.outcome!='accepted' ORDER BY r.id"
            if limit:
                query += f' LIMIT {int(limit)}'
            with Path(output).open('w') as f:
                for r in db.execute(query):
                    row = dict(r)
                    row['offsets'], row['decision'] = json.loads(row['offsets']), json.loads(row.pop('data'))
                    row['attempts'] = [json.loads(a[0]) for a in db.execute('SELECT data FROM attempts WHERE review_id=? ORDER BY pass,name', (row['id'],))]
                    f.write(dumps(row) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--unresolved-jsonl', type=Path)
    p.add_argument('--limit', type=int, default=50, help='0 exports all unresolved/failed reviews')
    a = p.parse_args()
    if a.limit < 0:
        p.error('Limit must be nonnegative')
    status(a.run, a.unresolved_jsonl, a.limit)
