#!/usr/bin/env python3
"""Numerical replay, local provenance round-trip and offline interaction checks."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sqlite3
import subprocess

import numpy as np

from analyze_split_embeddings import ROOT, compute
from embed_split_reviews import digest, save
from render_split_embeddings import render


TOKEN_AUDIT = r"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
import importlib.util,json,sys,warnings
from pathlib import Path
warnings.filterwarnings('ignore',message='urllib3 v2 only supports OpenSSL')
base=Path(sys.argv[1]);p=json.loads((base/'plan.json').read_bytes());spec=importlib.util.spec_from_file_location('frozen_qwen',base/'implementation/qwen3_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
i=p['model'];model=m.Qwen3Model(model_name=i['model_name'],revision=i['resolved_revision'],max_length=i['max_length'],local_files_only=True,load_weights=False)
assert model.get_provenance()==i
for d in p['documents']:
 assert len(model.tokenize_content(d['content_text']))==d['content_tokens']
 assert model.count_document_tokens(d['text'])==d['input_tokens']<=model.max_length
print(json.dumps({'documents_retokenized':len(p['documents']),'weights_loaded':False}))
"""


VIEWER_AUDIT = r"""
const fs=require('node:fs'),vm=require('node:vm'),html=fs.readFileSync(process.argv[1],'utf8');
const data=JSON.parse(html.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/)[1]),script=html.match(/<script>\n([\s\S]*?)\n<\/script>/)[1];
class Element{constructor(){this.children=[];this.listeners={};this.value='';this.textContent='';}add(o){this.children.push(o);if(!this.value)this.value=o.value;}append(...v){this.children.push(...v);}replaceChildren(...v){this.children=v;}addEventListener(n,f){this.listeners[n]=f;}}
const elements={},events={},document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),createTextNode:t=>({textContent:t})};elements.data=new Element();elements.data.textContent=JSON.stringify(data);
elements['review-pool']=new Element();elements['review-pool'].value='tokens';
const context={document,location:{hash:''},history:{replaceState(a,b,url){context.location.hash=url;}},Option:function(t,v){this.value=String(v);this.text=t;},addEventListener:(n,f)=>events[n]=f};vm.createContext(context);vm.runInContext(script,context);
function check(v,m){if(!v)throw Error(m);}
for(const c of data.panel.cases){
 context.location.hash='#case-'+c.id;events.hashchange();check(elements.review.value===c.id,'review hash failed');check(elements.source.textContent===c.text,'source changed');
 for(const condition of ['thinking','no-thinking']){const box=elements['sections-'+condition];check(box.children.map(d=>d.children[1].textContent).join('')===c.text,'section source changed');}
 for(const pool of ['equal','tokens']){elements['review-pool'].value=pool;elements['review-pool'].listeners.change();check(elements['review-neighbors'].children.length===3,'missing review neighbor columns');}
 elements.review.value=c.id;elements.review.listeners.change();check(context.location.hash==='#case-'+c.id,'review selector hash failed');
}
let pairs=0;
for(const g of data.games){
 context.location.hash='#game-'+g.appid;events.hashchange();check(Number(elements.game.value)===g.appid,'game hash failed');
 for(const method of Object.keys(data.methods)){
  elements['method-left'].value=method;elements['method-right'].value=method;elements['method-left'].listeners.change();
  const rankTable=elements['game-ranks-left'].children[0];check(rankTable.children.length===data.games.length,'missing ranked neighbors');
  const button=rankTable.children[1].children[1].children[0];button.listeners.click();check(Number(elements.pair.value)===data.methods[method].neighbors[g.appid][0].appid,'neighbor click failed');
  for(const other of data.games)if(other.appid!==g.appid){elements.pair.value=String(other.appid);elements.pair.listeners.change();check(elements['pair-evidence'].children.length===2,'missing evidence columns');check(elements['pair-evidence'].children.every(e=>e.children.length>1),'empty pair evidence');pairs++;}
 }
 elements.game.value=String(g.appid);elements.game.listeners.change();check(context.location.hash==='#game-'+g.appid,'game selector hash failed');
}
console.log(JSON.stringify({reviews:data.panel.cases.length,games:data.games.length,methods:Object.keys(data.methods).length,game_method_states:data.games.length*Object.keys(data.methods).length,pair_choices:pairs,source_displays:data.panel.cases.length*2}));
"""


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'a' and 'href' in attrs:
            self.links.append(attrs['href'])
        if tag == 'img':
            self.links.append(attrs['src'])


def verify(report, node, embedding_python):
    manifest = json.loads((report / 'manifest.json').read_bytes())
    for path, checksum in manifest['inputs'].items():
        if digest(Path(path)) != checksum:
            raise ValueError('Input hash differs')
    for name, checksum in manifest['implementation_sha256'].items():
        if digest(ROOT / name) != checksum:
            raise ValueError('Analysis implementation differs: ' + name)
    for name, checksum in manifest['files'].items():
        if digest(report / name) != checksum:
            raise ValueError('Report output differs: ' + name)
    data, plan, raw, reviews, games = compute(Path(manifest['base']))
    saved = json.loads((report / 'metrics.json').read_bytes())
    if data != saved or render(data) != (report / 'index.html').read_bytes().decode():
        raise ValueError('Full numerical/HTML replay differs')
    with np.load(report / 'pooled-vectors.npz', allow_pickle=False) as pooled:
        if pooled['review_methods'].tolist() != list(reviews) or pooled['game_methods'].tolist() != list(games):
            raise ValueError('Pooled vector method order differs')
        if not np.array_equal(pooled['review_vectors'], np.stack(list(reviews.values()))) or not np.array_equal(pooled['game_vectors'], np.stack(list(games.values()))):
            raise ValueError('Pooled vectors differ from numerical replay')
    db = report / 'embeddings.sqlite'
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.execute('PRAGMA query_only=ON')
        if list(conn.execute('PRAGMA foreign_key_check')):
            raise ValueError('Provenance foreign-key failure')
        template_id, template = conn.execute('SELECT template_id,text FROM embedding_templates').fetchone()
        if template != plan['template_text'] or template_id != hashlib.sha256(template.encode()).hexdigest():
            raise ValueError('Saved template differs')
        recipe_id, linked_template, recipe_json = conn.execute('SELECT recipe_id,template_id,configuration_json FROM embedding_recipes').fetchone()
        if linked_template != template_id or hashlib.sha256(recipe_json.encode()).hexdigest() != recipe_id or json.loads(recipe_json)['model'] != plan['model']:
            raise ValueError('Saved model/template recipe differs')
        documents = {row[0]: row[1:] for row in conn.execute('SELECT document_id,recipe_id,text,content_text,content_tokens,input_tokens,dimensions,dtype,embedding,embedding_sha256 FROM documents')}
        if len(documents) != len(plan['documents']):
            raise ValueError('SQL document count differs')
        for document, vector in zip(plan['documents'], raw):
            row = documents[document['id']]
            if row[:7] != (recipe_id, document['text'], document['content_text'], document['content_tokens'], document['input_tokens'], len(vector), '<f4'):
                raise ValueError('SQL input metadata differs')
            if hashlib.sha256(row[7]).hexdigest() != row[8] or not np.array_equal(np.frombuffer(row[7], dtype='<f4'), vector):
                raise ValueError('SQL vector checksum differs')
        counts = dict(conn.execute('SELECT condition,count(*) FROM occurrences GROUP BY condition'))
        if counts != {key: sum(map(len, rows.values())) for key, rows in plan['mappings'].items()}:
            raise ValueError('SQL source ownership counts differ')
        for condition in plan['mappings']:
            for case in plan['panel']['cases']:
                rows = list(conn.execute('SELECT o.source_start,o.source_end,d.content_text FROM occurrences o JOIN documents d USING(document_id) WHERE o.condition=? AND o.case_id=? ORDER BY o.section_index', (condition, case['id'])))
                if ''.join(row[2] for row in rows) != case['text'] or [r[:2] for r in rows] != [(r['start'], r['end']) for r in plan['mappings'][condition][case['id']]]:
                    raise ValueError('SQL source coverage differs')
    runtime = json.loads((Path(manifest['base']) / 'runtime.json').read_bytes())
    for name, item in runtime['assets'].items():
        path = Path(runtime['cached_checkpoint']) / name
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('Cached checkpoint asset differs')
    tokenizer = json.loads(subprocess.run([str(embedding_python), '-c', TOKEN_AUDIT, manifest['base']], capture_output=True, text=True, check=True).stdout)
    content = Links(); content.feed((report / 'index.html').read_bytes().decode())
    for link in content.links:
        if link.startswith('#case-'):
            if link[6:] not in data['review_evidence']:
                raise ValueError('Unknown review link')
        elif not (report / link).exists():
            raise ValueError('Broken report link: ' + link)
    result = subprocess.run([str(node), '-e', VIEWER_AUDIT, str(report / 'index.html')], capture_output=True, text=True)
    if result.returncode:
        raise ValueError('Viewer interaction check failed: ' + result.stderr)
    viewer = json.loads(result.stdout)
    result = {'status': 'verified', 'manifest_sha256': digest(report / 'manifest.json'),
              'unique_embeddings': len(raw), 'source_occurrences': counts, 'review_representation_methods': len(reviews),
              'game_comparison_methods': len(data['methods']), 'numeric_and_html_replay': True,
              'local_database_template_recipe_vectors_and_sources': True, 'checkpoint_asset_hashes': True,
              'tokenizer_audit': tokenizer, 'viewer_checks': viewer,
              'ui_scope': 'Offline mocked DOM; standalone heatmap inspected separately; no visual browser QA',
              'implementation_sha256': digest(Path(__file__))}
    save(report / 'verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--node', type=Path, required=True)
    parser.add_argument('--embedding-python', type=Path, default=ROOT.parent / '02_embeddingdataset/.venv/bin/python')
    args = parser.parse_args()
    print(json.dumps(verify(args.report.resolve(), args.node, args.embedding_python), indent=2))
