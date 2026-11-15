#!/usr/bin/env python3
"""Offline Plotly comparison viewer plus the existing map's array-format exports."""
import argparse
import json
import subprocess
from pathlib import Path
from plotly.offline import get_plotlyjs
from prepare_bounded_map import ROOT,save,sha


def build(base):
 data=json.loads((base/'analysis/metrics.json').read_bytes());out=base/'report';out.mkdir(exist_ok=True)
 gallery_python=ROOT.parent/'05_review-aggregation/.venv-analysis/bin/python'
 if len(data['frames'])>=10 and not (out/'seed-gallery.png').exists() and gallery_python.exists():subprocess.run([str(gallery_python),str(ROOT/'plot_bounded_gallery.py'),'--base',str(base)],check=True)
 data['timing']=json.loads((base/'analysis/timing-estimate.json').read_bytes()) if (base/'analysis/timing-estimate.json').exists() else None
 if (base/'analysis/relationship-evidence.json').exists():
  evidence=json.loads((base/'analysis/relationship-evidence.json').read_bytes())
  data['relationship_evidence_pairs']=[{k:p[k] for k in ['a','b','role']} for p in evidence['pairs']]
 payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
 html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bounded whole-review / section map comparison</title><style>__CSS__</style><main>
<h1>Whole reviews versus sections: bounded game maps</h1><p id="coverage-summary"></p>
<p class="notice">Compare original-space neighbors first. Each representation has its own geometry and UMAP fit. Matching settings or seed numbers do not align axes or make coordinate distances comparable across maps. Inspect local neighbors and their preservation, not matching coordinates.</p>
<p class="small"><a href="../analysis/original-space.json">Original-space results</a> · <a href="../analysis/metrics.json">Map and seed metrics</a> · <a href="../analysis/original-space.npz">Profiles and distances</a> · <a href="../cohort.json">Cohort and exclusions</a> · <a href="manifest.json">Provenance</a> · <a href="verification.json">Verification</a></p>
<div class="controls"><label>Game <select id="anchor"></select></label><label>Source draw <select id="sample"></select></label><label>Map seed <select id="seed"></select></label><label>Neighborhood <select id="k"></select></label><p id="anchor-detail"></p><p id="evidence-links" class="small"></p></div>
<section><h2>1. Original-space neighbors</h2><p>Cosine rankings before dimensionality reduction. Whole reviews are pooled equally. Sections are token-weighted within each review, normalized, then pooled equally per review. Review IDs remain matched. Bootstrap frequencies use 12 whole-review resamples, conditional on the frozen selected bank.</p><div id="neighbors" class="cols"></div><details><summary>Predeclared related candidates for this game</summary><p class="small">Selection families are useful reference groups, not exhaustive semantic judgments. Cross-family neighbors can be valid.</p><div id="related-candidates"></div></details></section>
<section><h2>2. Representation effect and source-sampling variation</h2><p>Method replacement compares whole and section profiles within the same draw. Source replacement compares adjacent cyclic whole-review draws; those contrasts are dependent descriptive summaries. A change in cosine or rank does not establish improved retrieval quality.</p><div id="resampling" class="scroll"></div><details><summary>Within-method source stability</summary><div id="within-stability" class="scroll"></div></details></section>
<section><h2>3. Local map neighborhoods</h2><p>Five map seeds for the complete selected review bank and three predeclared bootstrap draws. Each map is judged against its own source draw's original-space neighbors. In a set of this size, the geometry and the available comparison candidates depend on this selected cohort.</p><p><strong>Outlines:</strong> yellow = selected game; green = original-only neighbor; orange = map-only neighbor; blue = neighbor in both. Click a point or neighbor title to select that game. Pan and zoom each map independently.</p><div id="families"></div><div class="cols"><div id="map-whole" class="plot"></div><div id="map-sections" class="plot"></div></div><div id="map-summary" class="cols"></div><p class="small">Neighbor preservation is the fraction of original top-k neighbors also in the displayed Euclidean top-k. Trustworthiness penalizes map intrusions using original distance ranks. Neither measures semantic correctness.</p><div id="map-neighbors" class="cols"></div></section>
<section><details><summary>Generation timing and coverage</summary><div id="timing" class="scroll"></div></details><details><summary>Source coverage and predeclared families</summary><div id="coverage" class="scroll"></div></details><details><summary>Three frozen review examples for the selected game</summary><p class="small">First three in the seeded source order, without post-result selection.</p><div id="source-examples"></div></details><details><summary>Projection settings</summary><p id="settings" class="small"></p></details></section>
</main><script id="plotly-runtime">__PLOTLY__</script><script type="application/json" id="bounded-data">__DATA__</script><script id="bounded-viewer">__VIEWER__</script></html>'''
 for key,value in [('__CSS__',(ROOT/'bounded_map.css').read_text()),('__PLOTLY__',get_plotlyjs()),('__DATA__',payload),('__VIEWER__',(ROOT/'bounded_map_viewer.js').read_text())]:html=html.replace(key,value)
 if (out/'seed-gallery.png').exists():html=html.replace('</main>','<section><details><summary>Overview of all full-bank map seeds</summary><img src="seed-gallery.png" alt="Whole and section map neighborhoods across five independent projection seeds" style="width:100%;height:auto"></details></section></main>')
 if (out/'comparison.html').exists():html=html.replace('<p id="coverage-summary"></p>','<p id="coverage-summary"></p><p><a href="comparison.html">Compare with the 50-review pilot, including nested review-budget experiments</a></p>')
 if (out/'evidence.html').exists():html=html.replace('<p id="coverage-summary"></p>','<p id="coverage-summary"></p><p><a href="evidence.html">Inspect the reviews behind unusual relationships and related-game controls</a></p>')
 if (base/'publication.json').exists():
  publication=json.loads((base/'publication.json').read_bytes())
  import html as html_module
  title=html_module.escape(publication['title'])
  html=html.replace('<title>Bounded whole-review / section map comparison</title>','<title>'+title+'</title>').replace('<h1>Whole reviews versus sections: bounded game maps</h1>','<h1>'+title+'</h1>')
 if data['timing'] is None:
  html=html.replace('<details><summary>Generation timing and coverage</summary><div id="timing" class="scroll"></div></details>','')
 (out/'index.html').write_text(html)
 inputs=[base/'plan.json',base/'cohort.json',base/'panel.json',base/'sampling-paths.json',base/'embeddings/plan.json',base/'embeddings/embeddings.npz',base/'analysis/metrics.json',base/'analysis/original-space.json',base/'analysis/original-space.npz',ROOT/'requirements-bounded-map.lock']
 if (base/'analysis/timing-estimate.json').exists():inputs.append(base/'analysis/timing-estimate.json')
 if (out/'comparison.html').exists():inputs.extend([base/'analysis/coverage-comparison.json',base/'analysis/coverage-samples.npz'])
 if (out/'evidence.html').exists():inputs.append(base/'analysis/relationship-evidence.json')
 if (base/'publication.json').exists():inputs.append(base/'publication.json')
 implementation=['prepare_bounded_map.py','run_bounded_segments.py','embed_bounded_map.py','bounded_map_math.py','analyze_bounded_map.py','render_bounded_map.py','bounded_map_viewer.js','bounded_map.css','verify_bounded_map.py','experiments/bounded_map_cohort.py','estimate_bounded_runtime.py','run_bounded_map.py','plot_bounded_gallery.py']
 if (out/'comparison.html').exists():implementation.append('compare_review_coverage.py')
 if (out/'evidence.html').exists():implementation.extend(['analyze_relationship_evidence.py','verify_relationship_evidence.py'])
 if (base/'publication.json').exists():implementation.append('publish_bounded_map_v2.py')
 save(out/'manifest.json',{'kind':'bounded_map_comparison','base':str(base),'inputs':{str(p):sha(p) for p in inputs},'implementation':{n:sha(ROOT/n) for n in implementation},'files':{'index.html':sha(out/'index.html'),**{n:sha(out/n) for n in ['seed-gallery.png','comparison.html','evidence.html'] if (out/n).exists()}},'scope':'Offline viewer bundles Plotly.js 3.3.0, matching the existing map. Generated map JSONs retain the xs/ys/appids format; no existing full-map datasets or source DB rows are modified.'})
 return out

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();print(build(a.base.resolve()))
