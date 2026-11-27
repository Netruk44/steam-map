#!/usr/bin/env python3
"""Inspect a bounded preflight risk panel, including every allowable cut; no weights."""
import argparse
import collections
import html
import json
from pathlib import Path
import sys
import unicodedata
from tqdm import tqdm
from common import connect,digest,file_sha,meta,save
from shared.embedding_contract import review_template, tokenizer_model


def audit(run,panel,output):
    run,panel,output=run.resolve(),panel.resolve(),output.resolve()
    items=[json.loads(line) for line in panel.read_text().splitlines() if line.strip()]
    model,recipe=tokenizer_model(run)
    sys.path.insert(0,str(run/'assets/vendor'))
    from llm_constraints import candidates
    rows=[]
    with connect(run,readonly=True) as db:
        template = review_template(db, recipe)
        for item in tqdm(items,desc='Audit context-risk sources',smoothing=0):
            r=db.execute('SELECT r.*,g.label FROM reviews r JOIN games g USING(appid) WHERE r.id=?',(item['id'],)).fetchone()
            if r is None or digest(r['text'])!=item['text_sha256']:
                raise ValueError('Stale/unknown panel source: '+item['id'])
            text=r['text'];points=[0,*[c['offset'] for c in candidates(text,'punctuation-lines')],len(text)]
            lengths=[model.count_document_tokens(template.replace('{content}',text[a:b])) for a,b in zip(points,points[1:])]
            cats=collections.Counter(unicodedata.category(ch)[0] for ch in text)
            rows.append({**item,'text':text,'label':r['label'],'source_characters':len(text),
                'maximum_atomic_input_tokens':max(lengths),'unavoidable_over_context':max(lengths)>model.max_length,
                'nonascii_fraction':sum(ord(ch)>127 for ch in text)/len(text),
                'combining_mark_fraction':cats['M']/len(text),'letter_fraction':cats['L']/len(text),
                'braille_fraction':sum(0x2800<=ord(ch)<=0x28ff for ch in text)/len(text),
                'stored_reviews_for_game':db.execute('SELECT COUNT(*) FROM reviews WHERE appid=?',(r['appid'],)).fetchone()[0]})
        summary={'reviews':len(rows),'games':len({r['appid'] for r in rows}),'unique_texts':len({r['text_sha256'] for r in rows}),
            'no_candidates':sum(r['candidates']==0 for r in rows),'unavoidable_even_at_all_candidates':sum(r['unavoidable_over_context'] for r in rows),
            'could_fit_at_all_candidates':sum(not r['unavoidable_over_context'] for r in rows),
            'majority_combining_marks':sum(r['combining_mark_fraction']>.5 for r in rows),
            'majority_braille':sum(r['braille_fraction']>.5 for r in rows),
            'all_nonascii_majority':all(r['nonascii_fraction']>.5 for r in rows),
            'minimum_other_reviews_in_affected_games':min(r['stored_reviews_for_game']-sum(x['appid']==r['appid'] for x in rows) for r in rows),
            'hard_context_tokens':model.max_length,'panel_sha256':file_sha(panel),'model_weights_loaded':False,
            'source_revision':meta(db,'source_revision')}
    output.mkdir(parents=True,exist_ok=True)
    save(output/'data.json',{'summary':summary,'rows':rows})
    esc=lambda x:html.escape(str(x))
    body='<h1>Context-risk source panel</h1><p>Source text is preserved verbatim. Unicode metrics describe encoding, not semantic quality. No general Unicode filter is applied.</p><pre>'+esc(json.dumps(summary,indent=2))+'</pre>'
    for r in rows:
        body+='<details id="case-'+esc(r['id'])+'"><summary>'+esc(r['label'])+' · '+esc(r['id'])+' · '+str(r['whole_input_tokens'])+' tokens · '+str(r['candidates'])+' candidate boundaries</summary>'
        body+='<p>Largest atomic input with every allowable cut: '+str(r['maximum_atomic_input_tokens'])+' tokens. '+('Cannot fit the current hard context.' if r['unavoidable_over_context'] else 'Could fit in principle; actual selected cuts may still exceed context.')+'</p>'
        body+='<pre>'+esc(r['text'])+'</pre></details>'
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Context risks</title><style>body{background:#0b141b;color:#e0e9ef;font:16px system-ui;margin:24px}details{margin:16px 0;border:1px solid #385161;padding:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:450px;overflow:auto}</style>'+body)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--panel',type=Path,help='Default: RUN/context-risks.jsonl')
    p.add_argument('--output',type=Path,help='Default: RUN/context-risk-audit')
    a=p.parse_args();audit(a.run,a.panel or a.run/'context-risks.jsonl',a.output or a.run/'context-risk-audit')
