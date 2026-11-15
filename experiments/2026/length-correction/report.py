"""Offline evidence view; no annotations or new model requests."""
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'12_plotly-map'))
from prepare_bounded_map import sha,save


def render(output,plan,result):
    esc=lambda x:html.escape(str(x),quote=True)
    number=lambda x:'undefined' if x is None else f'{x:.3f}'
    pct=lambda x:f'{100*x:.1f}%'
    def table(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</table></div>'
    names={g['appid']:g['title'] for g in plan['games']};apps=list(names);held=plan['splits']['evaluation']
    body='<h1>Removing length-associated information</h1><p>'+f'{plan["source_reviews"]:,} reviews · {plan["source_snippets"]:,} snippets · 63 games · 21 correction-fit / 21 probe-fit / 21 evaluation games'+'</p><p>Cached vectors only. One shared correction within each representation; whole and snippet representations have separately fitted corrections. All original sources and pooling weights are retained.</p><p><a href="../analysis/results.json">Metrics and passages</a> · <a href="../analysis/profiles.npz">All profiles and bootstrap draws</a> · <a href="../plan.json">Frozen methods and game splits</a></p><p class="notice">Lower length predictability is not a semantic-quality score. All-63 rankings include fitting games; the evaluation-only panel uses disjoint held-out games. Projection and regression use within-game length trends; LEACE uses pooled calibration covariance. Normalization, new games and nonlinear relationships can reintroduce length signal. Identical texts cannot be distinguished by a shared deterministic transform.</p>'
    for mode,record in result['modes'].items():
        body+='<section><h2>'+esc(mode)+'</h2><p>'+f'{record["occurrences"]:,} input occurrences; {record["eval_novel_text_occurrences"]:,} evaluation occurrences have rendered inputs absent from both fitting groups.'+'</p>'
        body+=table(['Correction','Linear length R² before norm','Linear R² after norm','After norm: novel-text R²','Nonlinear R² after norm','Nonlinear: novel text','Mean cosine to original','Top-five overlap with raw','Bootstrap top-five overlap'],[
            [esc(name),number(r['probes']['before_normalization']['0.001']['all']['r2']),number(r['probes']['after_normalization']['0.001']['all']['r2']),
             number(r['probes']['after_normalization']['0.001']['novel_text']['r2']),number(r['nonlinear_probe']['all']['r2']),number(r['nonlinear_probe']['novel_text']['r2']),
             number(r['mean_original_cosine']),pct(r['top5_overlap_with_raw']),pct(r['bootstrap_top5_overlap'])] for name,r in record['methods'].items()])
        body+='<p>Each probe is refitted on the separate probe games after the correction is frozen. Primary ridge penalty is 0.001. R² is weighted by game/review mass; negative values mean worse than predicting the evaluation-set mean. Nonlinear probe is a finite random-feature RBF model, not a test of every nonlinear predictor. Bootstrap draws hold correction parameters fixed.</p>'
        body+='<details><summary>Linear probe regularization sensitivity</summary>'
        body+=table(['Correction','Penalty','Pre-norm R²','Post-norm R²','Post-norm novel-text R²'],[[esc(name),penalty,number(r['probes']['before_normalization'][penalty]['all']['r2']),number(v['all']['r2']),number(v['novel_text']['r2'])] for name,r in record['methods'].items() for penalty,v in r['probes']['after_normalization'].items()])+'</details>'
        body+='<h3>Recurring relationships, original 63-game candidate set</h3><p>Rank cells give B for A / A for B. Both games in each listed pair are in the held-out evaluation group; candidates span all groups.</p>'
        pairs=record['methods']['raw']['pairs']
        body+=table(['A / B']+[esc(n) for n in plan['methods']],[[esc(names[p['a']])+' / '+esc(names[p['b']])]+[str(r['pairs'][i]['rank_b_for_a'])+' / '+str(r['pairs'][i]['rank_a_for_b']) for r in record['methods'].values()] for i,p in enumerate(pairs)])
        body+='<details><summary>All-game versus evaluation-only neighborhoods</summary>'
        for app in held:
            ai=apps.index(app);hi=held.index(app)
            body+='<details><summary>'+esc(names[app])+'</summary>'
            body+=table(['Correction','Top five, all 63 candidates','Top five, evaluation-only 21'],[[esc(name),'<ol>'+''.join('<li>'+esc(names[a])+'</li>' for a in r['rankings'][0]['5'][ai])+'</ol>','<ol>'+''.join('<li>'+esc(names[a])+'</li>' for a in r['heldout_only_top5'][hi])+'</ol>'] for name,r in record['methods'].items()])+'</details>'
        body+='</details>'
        if mode=='sections':
            body+='<h3>Matched passage checks</h3><p>Queries and target passages were selected from the previous investigation before fitting. This small exploratory set is not a relevance benchmark. Retrieval ranks source reviews once and excludes every sibling of the query review. Candidate passages come only from evaluation games. Pair cosine uses the same fixed passages under every method.</p>'
            for qi,q in enumerate(record['methods']['raw']['passages']):
                body+='<details><summary>'+esc(q['name'])+' · '+esc(q['kind'])+'</summary>'
                if q['status']!='available':body+='<p>Selected phrase absent from the frozen segmentation; not silently replaced.</p></details>';continue
                body+='<div class="cols"><div><strong>'+esc(q['left']['case_id'])+'</strong><div class="source">'+esc(q['left']['text'])+'</div></div><div><strong>'+esc(q['right']['case_id'])+'</strong><div class="source">'+esc(q['right']['text'])+'</div></div></div>'
                body+=table(['Correction','Fixed-pair cosine','Target review rank: global / target game'],[[esc(name),number(r['passages'][qi]['fixed_pair_cosine']),str(r['passages'][qi]['target_review_rank_global'])+' / '+str(r['passages'][qi]['target_review_rank_within_target_game'])] for name,r in record['methods'].items()])
                for name,r in record['methods'].items():
                    body+='<details><summary>'+esc(name)+' · top five distinct source reviews</summary>'+''.join('<p>'+esc(v['case_id'])+' · '+number(v['cosine'])+'</p><div class="source">'+esc(v['text'])+'</div>' for v in r['passages'][qi]['matches'])+'</details>'
                body+='</details>'
        body+='</section>'
    body+='<details><summary>Exact game splits</summary>'+table(['Role','Games'],[[esc(role),', '.join(esc(names[a]) for a in group)] for role,group in plan['splits'].items()])+'</details><p>'+esc(plan['scope'])+'</p>'
    out=output/'report';out.mkdir(exist_ok=True);css=(ROOT.parent/'12_plotly-map/bounded_map.css').read_text()
    (out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Length correction experiment</title><style>'+css+'</style><main>'+body+'</main></html>')
    save(out/'manifest.json',{'inputs':{str(p):sha(p) for p in [output/'plan.json',output/'analysis/results.json',output/'analysis/profiles.npz',output/'fits/whole.npz',output/'fits/sections.npz']},
         'implementation':plan['implementation_sha256'],'files':{'index.html':sha(out/'index.html')},'scope':'Cached experiment; no browser visual QA claimed.'})
