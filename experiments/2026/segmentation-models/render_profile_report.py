#!/usr/bin/env python3
"""Standalone review-profile and source-passage discussion report."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from analyze_profile_stability import save, digest, ROOT

HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Review profiles · matched 50-review bank</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#203536;background:#f4f6f4;max-width:1500px;margin:30px auto;padding:0 22px}h1,h2,h3{line-height:1.2}section{margin:30px 0}a{color:#086c66}select,button{font:inherit;padding:6px;max-width:100%;margin:5px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:8px;text-align:left;border-bottom:1px solid #dce2de;vertical-align:top}.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:15px}.card,details{background:white;padding:12px;margin:10px 0;border-radius:5px}.text{white-space:pre-wrap;overflow-wrap:anywhere;max-height:25rem;overflow:auto;background:#f1f5f2;padding:10px}.meta{font-size:13px;color:#536965}.notice{background:#fff0d9;padding:14px}summary{cursor:pointer;font-weight:600}.scroll{overflow:auto}img{max-width:100%}label{display:inline-block;margin:5px}.match{border-left:3px solid #208278;padding:8px;margin:10px 0}.small{font-size:14px}#source-original{max-height:18rem}button{cursor:pointer;border:1px solid #bdcec5;background:white;border-radius:4px}@media(max-width:760px){.cols{display:block}body{padding:0 12px}}
</style>
<h1>Review profiles, with more source evidence</h1>
<p>600 uniformly sampled review IDs · 12 games × 50 reviews · 44 separate diagnostics · 18 preselected thinking cases.</p>
<p class="notice">Uniform within the frozen available review population, excluding deliberate diagnostic IDs. All constructions share membership. Repeated text from different review IDs retains its frequency. Rank changes and higher cosine scores do not establish better semantic matches.</p>
<nav><a href="#profiles">Game profiles</a> · <a href="#stability">Sampling variation</a> · <a href="#evidence">Game-pair evidence</a> · <a href="#topics">Passage probes</a> · <a href="#thinking">Thinking comparison</a> · <a href="#weak">Known weak match</a> · <a href="#sources">Source reviews</a></nav>
<p class="small"><a href="../analysis/profiles.json">Profile metrics</a> · <a href="../analysis/passages.json">Passage metrics</a> · <a href="../analysis/embeddings.sqlite">Local vector database</a> · <a href="../analysis/primary-cache.npz">Score matrices and centroid vectors</a> · <a href="verification.json">Verification</a> · <a href="manifest.json">Manifest</a></p>
<section id="profiles"><h2>Game profiles</h2>
<label>Anchor <select id="game"></select></label><label>Nested source count <select id="size"></select></label><label>Scoring family <select id="family"></select></label>
<p class="meta">Mean: token-weight sections within each review, normalize that review, then give every review one vote. Alignment: each review has mass 1/N, divided among its sections by source-content token count; both game marginals are enforced.</p>
<div id="ranks" class="cols"></div><details><summary>Full-50 pooling diagnostics</summary><p>Flat pools may overweight reviews with more sections or more text. MaxSim can reuse popular matches; compare it with its whole-review control. These diagnostics do not drive the main resampling comparison.</p><div id="diagnostics" class="scroll"></div></details>
</section>
<section id="stability"><h2>Method changes versus source-sampling variation</h2>
<p>Twelve matched nested draws at 10 and 25 without replacement. Full 50 is one fixed reference. Twelve whole-review bootstrap paths at 10/25/50 estimate variation conditional on this fixed bank; they are not independent new samples from Steam. Empirical ranges are descriptive, not confidence intervals.</p>
<img src="stability.png" alt="Top-five replacement caused by splitting versus by drawing different reviews, for mean and balanced alignment">
<div id="comparison-table" class="scroll"></div><details><summary>Within-method stability against full 50</summary><div id="stability-table" class="scroll"></div></details>
</section>
<section id="evidence"><h2>Sources behind game pairs</h2><label>Pair <select id="pair"></select></label><label>Construction <select id="evidence-method"></select></label>
<p class="meta">Highest positive contributions, not relevance judgments. Mean contributions use reconstructed review vectors; alignment shows actual passage matches and transported mass. The DSP/No Place Like Home pair is investigated here independently of the Factorio diagnostic.</p><div id="pair-evidence"></div>
<details><summary>DSP / No Place Like Home · strongest individual source matches</summary><p>Unconstrained pairwise cosine, with distinct review pairs; one source may appear in multiple pairs. These are not the balanced alignment score.</p><div id="dsp-matches" class="cols"></div></details></section>
<section id="topics"><h2>Passage matches for recurring subjects</h2><label>Fixed query <select id="probe"></select></label><label>Source bank <select id="probe-scope"></select></label>
<p class="meta">Shared instructed query vectors; one best hit per distinct source review. The primary corpus contains 600 reviews. The bounded corpus contains the same successful preselected thinking sources across all three modes. These probes have no relevance labels; inspect qualifications and weak-looking matches.</p><div id="probe-matches" class="cols"></div></section>
<section id="thinking"><h2>Cheap versus thinking · individual passages</h2><div id="thinking-status"></div><label>Preselected source <select id="thinking-case"></select></label><label>Retrieval target <select id="passage-target"></select></label>
<p class="meta">Every generated passage is used directly as a query against the same primary corpus. The entire query review, including sibling sections, is excluded. Query passages differ across modes, so this complements the shared fixed probes above. Difficult sources remain outside game profiles.</p><div id="thinking-matches" class="cols"></div></section>
<section id="weak"><h2>Known plausible-looking weak match</h2><p>Factorio review 211006656 versus No Place Like Home review 209778886. Both are diagnostics and excluded from primary profiles. This pair does not explain the DSP connection.</p><div id="weak-match" class="cols"></div></section>
<section id="sources"><h2>Original sources and exact sections</h2><label>Review <select id="source"></select></label><div id="source-meta"></div><div id="source-original" class="text"></div><div id="source-sections" class="cols"></div>
<details><summary>Source coverage per game</summary><div id="coverage" class="scroll"></div></details></section>
<script type="application/json" id="data">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),P=D.profiles,T=D.passages,ids=P.games.map(g=>g.appid),cases=Object.fromEntries(D.panel.cases.map(c=>[c.id,c]));
const $=id=>document.getElementById(id),el=(tag,text)=>{const x=document.createElement(tag);if(text!==undefined)x.textContent=text;return x;},fmt=x=>Number(x).toFixed(4),pct=x=>(100*x).toFixed(1)+'%';
function options(id,rows){for(const [v,t] of rows)$(id).add(new Option(t,v));}
function title(app){return P.games.find(g=>g.appid==app).title;}
function table(headers,rows){const t=el('table'),h=el('tr');h.append(...headers.map(x=>el('th',x)));t.append(h);for(const row of rows){const tr=el('tr');for(const v of row){const td=el('td');td.append(typeof v==='object'?v:document.createTextNode(String(v)));tr.append(td);}t.append(tr);}return t;}
function sourceLink(cid,label){const a=el('a',label||cases[cid].title+' · '+cases[cid].review_id);a.href='#source-'+cid;return a;}
function evidenceLink(a,b){const button=el('button',title(b));button.addEventListener('click',()=>{$('pair').value=String(P.evidence.findIndex(e=>e.a===Math.min(a,b)&&e.b===Math.max(a,b)));evidence();pairHash();$('evidence').scrollIntoView();});return button;}
function textBox(text){const d=el('div',text);d.className='text';return d;}
function hit(row){const d=el('div');d.className='match';d.append(sourceLink(row.case_id),el('div','cos '+fmt(row.score)+' · offsets '+row.start+':'+row.end),textBox(row.text));return d;}
options('game',P.games.map(g=>[g.appid,g.title]));$('game').value='1366540';options('size',[[10,'10'],[25,'25'],[50,'50']]);$('size').value='50';options('family',[['mean','Review means'],['alignment','Balanced alignment']]);
options('pair',P.evidence.map((e,i)=>[i,title(e.a)+' / '+title(e.b)]));$('pair').value=String(P.evidence.findIndex(e=>e.a===1366540&&e.b===1472660));options('evidence-method',Object.entries(P.methods));
options('probe',T.probes.map((q,i)=>[i,q.subject+' · '+q.text]));options('probe-scope',[['primary','Primary 600'],['bounded','Matched thinking subset']]);
options('thinking-case',T.passage_queries.map((q,i)=>[i,q.title+' · '+q.case_id+' · '+q.selection_role]));options('passage-target',[['primary_cheap','Primary cheap passages'],['primary_whole','Primary whole reviews']]);
options('source',D.panel.cases.map(c=>[c.id,c.title+' · '+c.review_id+' · '+c.selection_role]));
function ranks(){const gi=P.groups.findIndex(g=>g.family==='nested'&&g.size==Number($('size').value)),a=ids.indexOf(Number($('game').value)),methods=$('family').value==='mean'?[0,1]:[2,3],keys=Object.keys(P.methods);$('ranks').replaceChildren();for(const m of methods){const s=P.scores[gi][m],col=el('div');col.append(el('h3',P.methods[keys[m]]));const order=ids.map((v,j)=>j).filter(j=>j!==a).sort((i,j)=>s[a][j]-s[a][i]||ids[i]-ids[j]);col.append(table(['Rank','Game','Score'],order.map((j,i)=>[i+1,evidenceLink(ids[a],ids[j]),fmt(s[a][j])])));$('ranks').append(col);}const rows=Object.entries(P.diagnostics.scores).map(([k,s])=>[k,...ids.map((v,j)=>j).filter(j=>j!==a).sort((i,j)=>s[a][j]-s[a][i]||ids[i]-ids[j]).slice(0,5).map(j=>title(ids[j])+' '+fmt(s[a][j]))]);$('diagnostics').replaceChildren(table(['Full 50 only','1','2','3','4','5'],rows));}
function evidence(){const e=P.evidence[Number($('pair').value)],v=e.methods[$('evidence-method').value];$('pair-evidence').replaceChildren(el('p','Game score '+fmt(v.score)));for(const r of v.matches){const wrap=el('div');wrap.className='card';const left=r.left||{case_id:r.left_case_id,text:cases[r.left_case_id].text},right=r.right||{case_id:r.right_case_id,text:cases[r.right_case_id].text};wrap.append(el('p','Cos '+fmt(r.cosine)+' · contribution '+fmt(r.contribution)+(r.mass===undefined?'':' · flow '+fmt(r.mass))));const cols=el('div');cols.className='cols';for(const s of [left,right]){const c=el('div');c.append(sourceLink(s.case_id),textBox(s.text));cols.append(c);}wrap.append(cols);$('pair-evidence').append(wrap);}}
function probes(){const q=T.probes[Number($('probe').value)],scope=$('probe-scope').value;$('probe-matches').replaceChildren();for(const suffix of (scope==='primary'?['whole','cheap']:['whole','cheap','thinking'])){const col=el('div');col.append(el('h3',suffix));for(const r of q.matches[scope+'_'+suffix])col.append(hit(r));$('probe-matches').append(col);}}
function thinking(){const item=T.passage_queries[Number($('thinking-case').value)];$('thinking-matches').replaceChildren();if(!item)return;for(const mode of ['cheap','thinking']){const col=el('div');col.append(el('h3',mode+(item.same_boundaries?' · same boundaries':'')));for(const q of item.modes[mode]){const card=el('div');card.className='card';card.append(el('h4','Query '+q.query.start+':'+q.query.end),textBox(q.query.text));const details=el('details');details.append(el('summary','Top five distinct source reviews'));for(const r of q.matches[$('passage-target').value])details.append(hit(r));card.append(details);col.append(card);}$('thinking-matches').append(col);}}
function source(){const c=cases[$('source').value];$('source-meta').replaceChildren(el('p',c.title+' · '+c.review_id+' · '+c.selection_role+' · '+c.source_text_tokens+' cached source tokens'));$('source-original').textContent=c.text;$('source-sections').replaceChildren();for(const mode of ['cheap','thinking']){const rows=D.mappings[mode][c.id];if(!rows)continue;const col=el('div');col.append(el('h3',mode+' · '+rows.length+' sections'));for(const r of rows){col.append(el('p',r.start+':'+r.end+' · '+r.content_tokens+' embedding-tokenizer content tokens'),textBox(r.text));}$('source-sections').append(col);}}
function pairHash(){const e=P.evidence[Number($('pair').value)];history.replaceState(null,'','#pair-'+e.a+'-'+e.b+'-'+$('evidence-method').value);}
function hash(){const h=location.hash;if(h.startsWith('#source-')&&cases[h.slice(8)]){$('source').value=h.slice(8);source();$('sources').scrollIntoView();}else if(h.startsWith('#game-')&&ids.includes(Number(h.slice(6)))){$('game').value=h.slice(6);ranks();$('profiles').scrollIntoView();}else if(h.startsWith('#pair-')){const p=h.slice(6).split('-'),i=P.evidence.findIndex(e=>e.a===Number(p[0])&&e.b===Number(p[1]));if(i>=0){$('pair').value=String(i);if(p[2] in P.methods)$('evidence-method').value=p[2];evidence();$('evidence').scrollIntoView();}}else if(h.startsWith('#probe-')){const i=T.probes.findIndex(q=>q.id===h.slice(7));if(i>=0){$('probe').value=String(i);probes();$('topics').scrollIntoView();}}else if(h.startsWith('#thinking-')){const i=T.passage_queries.findIndex(q=>q.case_id===h.slice(10));if(i>=0){$('thinking-case').value=String(i);thinking();$('thinking').scrollIntoView();}}}
$('comparison-table').append(table(['Draws','N','Family','Median |score method Δ|','Median |source Δ|','Top-5 replacement: method','Top-5 replacement: source'],P.comparisons.map(r=>[r.family,r.size,r.baseline.includes('alignment')?'alignment':'mean',fmt(r.paired_absolute_method_effect.median),fmt(r.between_draw_unsplit_variation.median),pct(r.top5_replacement_method_effect.mean),pct(r.top5_replacement_source_variation.mean)])));
$('stability-table').append(table(['Draws','N','Method','Top-5 overlap vs full50','Top1 changed','Median |score Δ|','Distinct sources mean'],P.stability.map(r=>[r.family,r.size,r.method,pct(r.top5_overlap.mean),pct(r.top1_changed_fraction),fmt(r.score_absolute_error_vs_full50.median),r.distinct_sources_per_game.mean.toFixed(1)])));
$('coverage').append(table(['Game','Eligible','Selected','Insufficient','Split reviews','Sections'],P.games.map(g=>{const c=T.coverage.find(c=>c.appid===g.appid);return[g.title,g.eligible_reviews,g.selected_reviews,String(g.insufficient_for_target),c.split_reviews,c.sections];})));
$('thinking-status').append(el('p',T.thinking_coverage.matched+'/'+T.thinking_coverage.planned+' matched completed sources. Cheap all644: '+(T.costs.cheap.seconds/60).toFixed(1)+' min; cheap bounded18: '+(T.costs.cheap.planned18.seconds/60).toFixed(1)+' min. Thinking bounded18: '+(T.costs.thinking.seconds/60).toFixed(1)+' min, '+T.costs.thinking.reasoning_tokens.toLocaleString()+' reasoning tokens. Failed/unmatched: '+(T.thinking_coverage.failed_or_unmatched_ids.join(', ')||'none')+'.'));
$('thinking-status').append(table(['Mode / subset','Recorded min','Reasoning tokens','Sections','Statuses'],['cheap','thinking'].flatMap(mode=>['ordinary12','difficult6'].map(stratum=>{const c=T.costs[mode][stratum];return[mode+' / '+stratum,(c.seconds/60).toFixed(2),c.reasoning_tokens,c.sections,JSON.stringify(c.statuses)];}))));
for(const mode of ['unsplit','cheap']){const r=T.named_weak_pair[mode],col=el('div');col.append(el('h3',mode+' · max cos '+fmt(r.max_cosine)));for(const [side,cid] of [['left',T.named_weak_pair.left_case_id],['right',T.named_weak_pair.right_case_id]]){col.append(sourceLink(cid));for(const s of r[side])col.append(textBox(s.text));}col.append(el('p','Pairwise cosine matrix: '+r.cosines.map(a=>a.map(fmt).join(', ')).join(' / ')));$('weak-match').append(col);}
for(const group of T.dsp_nplh){const col=el('div');col.append(el('h3',group.condition));for(const row of group.matches.slice(0,10)){const d=el('details');d.append(el('summary','Cos '+fmt(row.score)+' · '+row.left.review_id+' / '+row.right.review_id));for(const r of [row.left,row.right])d.append(sourceLink(r.case_id),textBox(r.text));col.append(d);}$('dsp-matches').append(col);}
for(const id of ['game','size','family'])$(id).addEventListener('change',ranks);for(const id of ['pair','evidence-method'])$(id).addEventListener('change',()=>{evidence();pairHash();});for(const id of ['probe','probe-scope'])$(id).addEventListener('change',probes);for(const id of ['thinking-case','passage-target'])$(id).addEventListener('change',thinking);$('source').addEventListener('change',()=>{history.replaceState(null,'','#source-'+$('source').value);source();});addEventListener('hashchange',hash);
ranks();evidence();probes();thinking();source();hash();
</script>
</html>'''


def render(data):
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    return HTML.replace('__DATA__',payload)


def plot_profiles(profiles,out):
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='review-mpl-'));os.environ.setdefault('XDG_CACHE_HOME',tempfile.mkdtemp(prefix='review-xdg-'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,baseline,label in zip(axes,['whole_mean','whole_alignment'],['Equal-review means','Source-balanced alignment']):
        rows=[r for r in profiles['comparisons'] if r['baseline']==baseline];xs=np.arange(len(rows));width=.36
        ax.bar(xs-width/2,[r['top5_replacement_method_effect']['mean'] for r in rows],width,label='Split vs whole · same draw',color='#16857c')
        ax.bar(xs+width/2,[r['top5_replacement_source_variation']['mean'] for r in rows],width,label='Whole vs whole · different draws',color='#b77938')
        ax.set_xticks(xs,[r['family']+'\nN='+str(r['size']) for r in rows]);ax.set_title(label);ax.set_ylim(0,.35);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean fraction of top five replaced');axes[1].legend(fontsize=9)
    fig.suptitle('How much changes: splitting compared with source sampling?');fig.tight_layout();fig.savefig(out/'stability.png',dpi=160);plt.close(fig)


def build(base):
    profiles=json.loads((base/'analysis/profiles.json').read_bytes()); passages=json.loads((base/'analysis/passages.json').read_bytes()); ep=json.loads((base/'embeddings/plan.json').read_bytes())
    out=base/'report';out.mkdir(exist_ok=True);data={'profiles':profiles,'passages':passages,'panel':ep['panel'],'mappings':ep['mappings']}
    (out/'index.html').write_text(render(data))
    plot_profiles(profiles,out)
    implementation=['profile_sampling.py','prepare_profile_experiment.py','embed_profile_bank.py','profile_math.py','analyze_profile_stability.py','retrieve_profile_passages.py','render_profile_report.py','verify_profile_experiment.py','split_embedding_math.py']
    inputs=[base/'plan.json',base/'embeddings/plan.json',base/'embeddings/embeddings.npz',base/'analysis/profiles.json',base/'analysis/passages.json',base/'analysis/primary-cache.npz',base/'analysis/primary-cache.json',base/'analysis/embeddings.sqlite',base/'cheap/results.json',base/'thinking/results.json']
    manifest={'kind':'expanded_review_profile_report','base':str(base),'implementation':{name:digest(ROOT/name) for name in implementation},'inputs':{str(p):digest(p) for p in inputs},'files':{name:digest(out/name) for name in ['index.html','stability.png']}}
    save(out/'manifest.json',manifest);return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();print(build(a.base.resolve()))
