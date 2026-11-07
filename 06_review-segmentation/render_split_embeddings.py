"""Standalone interactive evidence viewer for the matched embedding experiment."""
import html
import json


def render(data):
    e = html.escape
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Split review embeddings and game similarity</title>',
             '<style>body{font:16px/1.5 system-ui;max-width:1650px;margin:28px auto;padding:0 22px;background:#f4f7f6;color:#233c3a}a{color:#06796e}table{width:100%;border-collapse:collapse;background:white;font-size:14px}th,td{padding:8px;text-align:left;border-bottom:1px solid #ddd;vertical-align:top}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.triple{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}details{background:white;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:650}.notice{background:#fff0da;padding:14px}select{max-width:100%;padding:8px;font-size:15px;width:100%;margin:6px 0}.chunk,pre{white-space:pre-wrap;overflow-wrap:anywhere}.chunk{padding:10px;background:#eaf4f0;border-left:3px solid #168575;margin:8px 0}.small{font-size:12px;color:#546}.chunks{max-height:65vh;overflow:auto}button{border:0;background:none;padding:0;color:#06796e;font:inherit;text-align:left;cursor:pointer}.cos td{text-align:right}img{max-width:100%}@media(max-width:900px){.grid,.triple{display:block}}</style>',
             '<h1>Split review embeddings → review and game representations</h1><p>30 matched reviews · 12 games · fresh Qwen3-Embedding-4B vectors · unsplit, thinking and no-thinking source text.</p>',
             '<p><a href="metrics.json">All numerical evidence</a> · <a href="pooled-vectors.npz">Pooled vectors</a> · <a href="embeddings.sqlite">Inputs, vectors and template provenance database</a> · <a href="manifest.json">Audit identities</a></p>',
             '<div class="notice">'+e(data['scope'])+' Each comparison uses the same sources and embedding recipe. Means and mixture alignments are different scoring functions. Movement is evidence of changed representation, not a semantic accuracy score.</div>',
             '<h2>How much do reconstructed reviews move?</h2><table><tr><th>Review representation</th><th>Median cosine to unsplit</th><th>Minimum cosine</th><th>Largest movement case</th></tr>']
    by_case = {c['id']: c for c in data['panel']['cases']}
    for key, summary in data['review_summary'].items():
        cid = summary['largest_movement_case']
        parts.append('<tr><td>'+e(data['review_methods'][key]['label'])+'</td><td>'+format(summary['median_cosine_to_unsplit'], '.4f')+'</td><td>'+format(summary['min_cosine_to_unsplit'], '.4f')+'</td><td><a href="#case-'+cid+'">'+e(by_case[cid]['title']+' / '+str(by_case[cid]['review_id']))+'</a></td></tr>')
    paired = data['paired_review_comparisons']
    worst = paired['tokens']['largest_disagreement_case']
    changed_note = (' Among the '+str(paired['tokens']['changed_reviews'])+' reviews whose partitions changed, token-weighted median cosine is '+format(paired['tokens']['changed_only_median_cosine'], '.4f')+'.') if paired['tokens']['changed_reviews'] else ''
    parts.append('</table><p><strong>Thinking versus no-thinking pooled reviews:</strong> median cosine '+format(paired['equal']['median_cosine'], '.4f')+' with equal sections and '+format(paired['tokens']['median_cosine'], '.4f')+' with token weighting.'+changed_note+' <a href="#case-'+worst+'">Largest thinking/non-thinking disagreement: '+e(by_case[worst]['title'])+'</a>. The table above compares each with the original unsplit review.</p><p>Equal sections gives every section the same weight within its review. Token weighting uses source text only. Both normalize the reconstructed review before the main equal-review game comparison.</p><h2 id="review-area">Inspect a review</h2><select id="review" aria-label="Review"></select><p id="review-meta"></p><details><summary>Original review: fresh unsplit embedding control</summary><pre id="source"></pre></details><div id="review-cosines"></div><p>Cross-section matches below are within the same source review and often overlap in text. They diagnose partition differences, not independent semantic retrieval.</p><div class="grid">')
    for condition, label in (('thinking', 'Thinking sections'), ('no-thinking', 'No-thinking sections')):
        parts.append('<section><h3>'+label+'</h3><div id="sections-'+condition+'" class="chunks"></div></section>')
    parts.append('</div><details><summary>Nearest other source reviews after pooling</summary><label for="review-pool">Section pooling</label><select id="review-pool"><option value="tokens">Token weighted</option><option value="equal">Equal sections</option></select><p>The entire query review is excluded; a split review receives only one result.</p><div id="review-neighbors" class="triple"></div></details>'
             '<h2 id="game-area">Game comparisons</h2><p>Hierarchical methods give each normalized source review one vote. Flat methods expose the extra source votes from section count or text length. Nominal shares are not exact influence after normalization; removal drift measures sensitivity to deleting a review.</p><label for="game">Anchor game</label><select id="game"></select><div class="grid">')
    for side in ('left', 'right'):
        parts.append('<section><select id="method-'+side+'" aria-label="Game method '+side+'"></select><p id="game-stats-'+side+'"></p><div id="game-ranks-'+side+'"></div><details><summary>Source weight and removal sensitivity</summary><div id="game-mass-'+side+'"></div></details></section>')
    parts.append('</div><h3>Inspect a game pair</h3><p>Choose a target or click a neighbor above. Centroid evidence shows review-pair cosines, not a score decomposition. Mixtures show high-mass matched sections; an optimal alignment may not be unique.</p><select id="pair" aria-label="Compared game"></select><div id="pair-evidence" class="grid"></div>'
             '<h2>All aggregation methods</h2><p>Each method uses its own unsplit scoring/weighting control. Best-section matching can benefit from more target sections. Balanced alignment forces the full source mass on both sides to participate. Mean scores are comparable only within a scoring family.</p><div class="scroll"><table><tr><th>Method</th><th>Own unsplit control</th><th>Mean top-5 overlap</th><th>Changed top-1 / 12</th><th>Pair-score Spearman</th><th>Mean score: control → method</th><th>Mean absolute score change (same family)</th></tr>')
    for key, method in data['methods'].items():
        s = method['summary']
        parts.append('<tr><td>'+e(method['label'])+'</td><td>'+e(method['reference'])+'</td><td>'+format(s['mean_top5_overlap_to_own_control'], '.3f')+'</td><td>'+str(s['changed_top1_games'])+'</td><td>'+format(s['pair_score_spearman_to_own_control'], '.3f')+'</td><td>'+format(s['control_mean_pair_score'], '.4f')+' → '+format(s['mean_pair_score'], '.4f')+'</td><td>'+format(s['mean_absolute_score_change_to_own_control'], '.4f')+'</td></tr>')
    parts.append('</table></div><details><summary>Exportable original-space game cosine heatmaps</summary><a href="game-cosines.png"><img src="game-cosines.png" alt="Four matched centroid cosine matrices for the 12 sampled games"></a></details><h2>Definitions and provenance</h2><ul>')
    for note in data['notes']:
        parts.append('<li>'+e(note)+'</li>')
    parts.append('</ul><details><summary>Exact common input template and embedding model recipe</summary><pre>'+e(data['template_text'])+'</pre><pre>'+e(json.dumps(data['model'], indent=2))+'</pre></details>')
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    parts.append('<script type="application/json" id="data">'+payload+'</script><script>\n'+SCRIPT+'\n</script></html>')
    return ''.join(parts)


SCRIPT = r"""
const data=JSON.parse(document.getElementById('data').textContent),cases=data.panel.cases,caseBy=Object.fromEntries(cases.map(c=>[c.id,c])),games=data.games,gameBy=Object.fromEntries(games.map(g=>[g.appid,g]));
const get=id=>document.getElementById(id),el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
const fmt=x=>Number(x).toFixed(4),link=cid=>{const a=el('a',caseBy[cid].title+' / '+caseBy[cid].review_id);a.href='#case-'+cid;return a;};
for(const c of cases)get('review').add(new Option(c.title+' — '+c.review_id,c.id));
get('review').value=data.review_summary['thinking/tokens'].largest_movement_case;
for(const g of games)get('game').add(new Option(g.title,g.appid));
get('game').value='427520';
for(const side of ['left','right'])for(const [key,m] of Object.entries(data.methods))get('method-'+side).add(new Option(m.label,key));
get('method-left').value='thinking/review_tokens';get('method-right').value='no-thinking/review_tokens';
function table(headers,rows){const t=el('table'),h=el('tr');for(const x of headers)h.append(el('th',x));t.append(h);for(const row of rows){const tr=el('tr');for(const value of row){const td=el('td');if(typeof value==='object')td.append(value);else td.textContent=String(value);tr.append(td);}t.append(tr);}return t;}
function renderReview(){
 const c=caseBy[get('review').value],evidence=data.review_evidence[c.id];get('source').textContent=c.text;get('review-meta').textContent=c.selection_role+' · '+Array.from(c.text).length+' characters';
 const labels=data.review_method_order.map(k=>data.review_methods[k].label),rows=labels.map((label,i)=>[label,...evidence.cosines[i].map(fmt)]);get('review-cosines').replaceChildren(table(['Cosine',...labels],rows));
 for(const condition of ['thinking','no-thinking']){const box=get('sections-'+condition);box.replaceChildren();for(const [i,s] of evidence.sections[condition].entries()){const div=el('div');div.className='chunk';const info=el('div',(i+1)+' · '+s.content_tokens+' text tokens · cosine to whole '+fmt(s.cosine_to_unsplit)+' · best opposite section '+(s.best_opposite_section+1)+' ('+fmt(s.best_opposite_cosine)+')');info.className='small';div.append(info,document.createTextNode(s.text));box.append(div);}}
 const container=get('review-neighbors');container.replaceChildren();for(const method of ['unsplit','thinking/'+get('review-pool').value,'no-thinking/'+get('review-pool').value]){const section=el('section');section.append(el('h4',data.review_methods[method].label));for(const n of data.review_neighbors[method][c.id]){const p=el('div');p.className='chunk';p.append(link(n.case_id),el('div',fmt(n.cosine)+(caseBy[n.case_id].appid===c.appid?' · same game':'')),el('div',caseBy[n.case_id].text.slice(0,160)));section.append(p);}container.append(section);}
}
function renderGame(){
 const app=Number(get('game').value),oldPair=get('pair').value;get('pair').replaceChildren();for(const g of games)if(g.appid!==app)get('pair').add(new Option(g.title,g.appid));get('pair').value=oldPair&&Number(oldPair)!==app?oldPair:String(app===1366540?427520:1366540);
 for(const side of ['left','right']){
  const key=get('method-'+side).value,m=data.methods[key],ref=data.methods[m.reference],g=gameBy[app],rankBy=Object.fromEntries(ref.neighbors[app].map(r=>[r.appid,r]));
  get('game-stats-'+side).textContent=m.score_name+' · '+g.case_ids.length+' source reviews · control: '+ref.label;
  const rows=m.neighbors[app].map(row=>{const b=el('button',gameBy[row.appid].title);b.addEventListener('click',()=>{get('pair').value=String(row.appid);renderPair();});return [row.rank,b,fmt(row.score),rankBy[row.appid].rank,fmt(rankBy[row.appid].score)];});get('game-ranks-'+side).replaceChildren(table(['Rank','Game','Score','Control rank','Control score'],rows));
  const sourceRows=g.case_ids.map(cid=>[link(cid),m.family==='centroid'?(100*m.source_mass[app][cid]).toFixed(1)+'%':(100/g.case_ids.length).toFixed(1)+'%',m.family==='centroid'?fmt(m.leave_one_review_out_drift[app][cid]):'Mass constrained / weighted by source']);get('game-mass-'+side).replaceChildren(table(['Review','Nominal mass','Removal cosine drift'],sourceRows));
 }
 renderPair();
}
function ownerText(owner,condition){return condition==='unsplit'?caseBy[owner.case_id].text:data.review_evidence[owner.case_id].sections[condition][owner.section_index].text;}
function renderPair(){
 const app=Number(get('game').value),other=Number(get('pair').value),container=get('pair-evidence');container.replaceChildren();
 for(const side of ['left','right']){const key=get('method-'+side).value,m=data.methods[key],section=el('section');section.append(el('h4',m.label));
  if(m.family==='centroid'){
   const rkey=m.condition==='unsplit'?'unsplit':m.condition+'/'+(key.endsWith('tokens')?'tokens':'equal'),matrix=data.review_similarities[rkey],pairs=[];
   for(const a of gameBy[app].case_ids)for(const b of gameBy[other].case_ids)pairs.push({a,b,score:matrix[cases.findIndex(c=>c.id===a)][cases.findIndex(c=>c.id===b)]});pairs.sort((a,b)=>b.score-a.score);
   for(const p of pairs.slice(0,6)){const detail=el('details'),summary=el('summary','Review cosine '+fmt(p.score));detail.append(summary,link(p.a),el('pre',caseBy[p.a].text),link(p.b),el('pre',caseBy[p.b].text));section.append(detail);}
  }else{
   const pairkey=Math.min(app,other)+':'+Math.max(app,other),reverse=app>other;
   for(const pair of m.evidence[pairkey]){const a=reverse?pair.right:pair.left,b=reverse?pair.left:pair.right,detail=el('details'),summary=el('summary','Aligned/query mass '+(100*pair.mass).toFixed(1)+'% · cosine '+fmt(pair.cosine));detail.append(summary,link(a.case_id),el('pre',ownerText(a,m.condition)),link(b.case_id),el('pre',ownerText(b,m.condition)));section.append(detail);}
  }
  container.append(section);
 }
}
function fromHash(){const hash=decodeURIComponent(location.hash.slice(1));if(hash.startsWith('case-')&&caseBy[hash.slice(5)]){get('review').value=hash.slice(5);renderReview();}if(hash.startsWith('game-')&&gameBy[hash.slice(5)]){get('game').value=hash.slice(5);renderGame();}}
get('review').addEventListener('change',()=>{history.replaceState(null,'','#case-'+get('review').value);renderReview();});get('review-pool').addEventListener('change',renderReview);get('game').addEventListener('change',()=>{history.replaceState(null,'','#game-'+get('game').value);renderGame();});for(const side of ['left','right'])get('method-'+side).addEventListener('change',renderGame);get('pair').addEventListener('change',renderPair);addEventListener('hashchange',fromHash);renderReview();renderGame();fromHash();
"""
