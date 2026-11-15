#!/usr/bin/env python3
"""Empirical pilot costs and token-band extrapolation; cached work is counted separately."""
import argparse
import json
from pathlib import Path
import numpy as np
from prepare_bounded_map import save

BANDS=[(0,32),(33,128),(129,512),(513,2048),(2049,8192)]

def estimate(base):
 population=json.loads((base/'population.json').read_bytes());tokens=json.loads((base/'token-preflight.json').read_bytes())['rows'];panel=json.loads((base/'panel.json').read_bytes());plan=json.loads((base/'plan.json').read_bytes());record=json.loads((base/'segmentation/results.json').read_bytes());ep=json.loads((base/'embeddings/plan.json').read_bytes())
 selected={c['id'] for c in panel['cases']};eligible={c['id'] for c in population['cases'] if 0<tokens[c['id']]['content_tokens'] and tokens[c['id']]['input_tokens']<=8192};new=[];reused=[]
 for c in record['cases']:
  r=c['results']['ids']
  if r['status']!='complete':continue
  row={'case_id':c['id'],'tokens':tokens[c['id']]['content_tokens'],'seconds':r['seconds'],'sections':len(r['chunks'])}
  (reused if 'reuse_origin' in c else new).append(row)
 bands=[];additional=eligible-selected
 for lo,hi in BANDS:
  measured=[r for r in new if lo<=r['tokens']<=hi];extra=[cid for cid in additional if lo<=tokens[cid]['content_tokens']<=hi];full=[cid for cid in eligible if lo<=tokens[cid]['content_tokens']<=hi]
  bands.append({'tokens':[lo,hi],'fresh_pilot_reviews':len(measured),'all_eligible_reviews':len(full),'additional_reviews_after_pilot':len(extra),
    'measured_mean_seconds':float(np.mean([r['seconds'] for r in measured])) if measured else None,
    'measured_mean_sections':float(np.mean([r['sections'] for r in measured])) if measured else None,
    'estimated_additional_segmentation_seconds':len(extra)*float(np.mean([r['seconds'] for r in measured])) if measured else None})
 vector_rows=[]
 for d in ep['documents']:
  m=json.loads((base/'embeddings/vectors'/(d['id']+'.json')).read_bytes());vector_rows.append({'tokens':d['input_tokens'],'seconds':m['seconds'],'reused':'reuse_origin' in m})
 vector_bands=[]
 for lo,hi in BANDS:
  fresh=[r for r in vector_rows if not r['reused'] and lo<=r['tokens']<=hi]
  vector_bands.append({'input_tokens':[lo,hi],'fresh_inputs':len(fresh),'mean_seconds':float(np.mean([r['seconds'] for r in fresh])) if fresh else None})
 documents={d['id']:d for d in ep['documents']};bundles={cid:{r['document_id'] for mode in ['whole','sections'] for r in ep['mappings'][mode][cid]} for cid in selected}
 def input_cost(key):
  n=documents[key]['input_tokens']
  return next(b['mean_seconds'] for b in vector_bands if b['input_tokens'][0]<=n<=b['input_tokens'][1])
 embedding_projection=[]
 for lo,hi in BANDS:
  chosen=[cid for cid in selected if lo<=tokens[cid]['content_tokens']<=hi];extra=[cid for cid in additional if lo<=tokens[cid]['content_tokens']<=hi]
  costs=[]
  for cid in chosen:
   values=[input_cost(key) for key in bundles[cid]]
   if all(v is not None for v in values):costs.append(sum(values))
  embedding_projection.append({'source_tokens':[lo,hi],'pilot_reviews_used':len(costs),'additional_reviews':len(extra),
   'mean_inputs_per_review':float(np.mean([len(bundles[cid]) for cid in chosen])) if chosen else None,
   'mean_model_seconds_per_review':float(np.mean(costs)) if costs else None,
   'estimated_additional_seconds_without_cross_review_reuse':len(extra)*float(np.mean(costs)) if costs else (0 if not extra else None)})
 dedup_ratio=len(documents)/sum(len(v) for v in bundles.values());projected=[b['estimated_additional_seconds_without_cross_review_reuse'] for b in embedding_projection]
 embedding_estimate=sum(projected) if all(v is not None for v in projected) else None
 incomplete=[b['tokens'] for b in bands if b['additional_reviews_after_pilot'] and b['estimated_additional_segmentation_seconds'] is None]
 pipeline=json.loads((base/'pipeline.json').read_bytes()) if (base/'pipeline.json').exists() else {}
 result={'stage_wall_seconds':{name:entry.get('wall_seconds') for name,entry in pipeline.get('stages',{}).items()},'pilot_reviews':len(selected),'full_eligible_reviews':len(eligible),'review_count_multiplier':len(eligible)/len(selected),'additional_reviews_after_pilot':len(additional),
  'segmentation':{'fresh_reviews':len(new),'reused_reviews':len(reused),'fresh_recorded_seconds':sum(r['seconds'] for r in new),'avoided_recorded_seconds_from_cache':sum(r['seconds'] for r in reused),
   'token_bands':bands,'estimated_additional_seconds_by_band':None if incomplete else sum(b['estimated_additional_segmentation_seconds'] or 0 for b in bands),'unmeasured_additional_bands':incomplete,
   'estimated_supported_additional_seconds':sum(b['estimated_additional_segmentation_seconds'] or 0 for b in bands),
   'supported_additional_reviews':sum(b['additional_reviews_after_pilot'] for b in bands if b['estimated_additional_segmentation_seconds'] is not None),
   'unmeasured_additional_reviews':sum(b['additional_reviews_after_pilot'] for b in bands if b['estimated_additional_segmentation_seconds'] is None)},
  'embedding':{'unique_inputs':len(vector_rows),'fresh_inputs':sum(not r['reused'] for r in vector_rows),'reused_inputs':sum(r['reused'] for r in vector_rows),
   'fresh_recorded_seconds':sum(r['seconds'] for r in vector_rows if not r['reused']),'token_bands':vector_bands,'source_length_projection':embedding_projection,'pilot_unique_to_per_source_input_ratio':dedup_ratio,
   'estimated_supported_additional_seconds_without_cross_review_reuse':sum(v or 0 for v in projected),
   'estimated_supported_additional_seconds_at_pilot_dedup_rate':sum(v or 0 for v in projected)*dedup_ratio,
   'unmeasured_additional_reviews':sum(b['additional_reviews'] for b in embedding_projection if b['estimated_additional_seconds_without_cross_review_reuse'] is None),
   'estimated_additional_seconds_without_cross_review_reuse':embedding_estimate,'estimated_additional_seconds_at_pilot_dedup_rate':embedding_estimate*dedup_ratio if embedding_estimate is not None else None},
  'caveats':'Time samples include model execution/prefill/constraint work, exclude model loading, checkpoint serialization, source/cache validation and other orchestration. Completed stage wall times are recorded separately. Full-review segmentation estimate uses mean fresh pilot cost within predeclared content-token bands; this is a model-time extrapolation, not a full pipeline wall-time promise or confidence interval. Checkpoint overhead need not scale linearly. Additional full-run cache hits can reduce it. The embedding projection uses pilot section yields within source-length bands and measured fresh per-input costs within input-length bands. It reports an assumption of no cross-review input reuse and a separate assumption of the pilot deduplication rate. Both are rough model-time scenarios, not bounds or confidence intervals; actual new section lengths, content and cache hits remain unknown. CPU and GPU share the same unified memory pool.'}
 save(base/'analysis/timing-estimate.json',result);return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();estimate(a.base.resolve())
