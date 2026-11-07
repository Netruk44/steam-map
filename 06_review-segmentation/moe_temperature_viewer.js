'use strict';
const data = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const byId = new Map(data.cases.map(c => [c.id, c]));
function node(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function table(headers, values) {
  const t = node('table'), head = node('tr');
  headers.forEach(v => head.append(node('th', v))); t.append(head);
  values.forEach(row => { const tr = node('tr'); row.forEach(v => tr.append(node('td', String(v)))); t.append(tr); });
  return t;
}
if (data.calibration) {
  const fit = data.calibration;
  $('summaries').append(node('h2', 'Target calibration · separate 27B reviews'));
  $('summaries').append(node('p', `${fit.global.reviews} training reviews; ${fit.global.eligible_reviews} have candidate boundaries. None of the 128 evaluation IDs enter the fit. Target means weight each eligible review equally.`));
  $('summaries').append(table(['Target', 'Training reviews', 'With candidates', 'Expected split rate'], [
    ['Global', fit.global.reviews, fit.global.eligible_reviews, `${(100 * fit.global.rate).toFixed(1)}%`],
    ...fit.length_bins.map(b => [`Tokens ${b.lower_tokens}–${b.upper_tokens === null ? '∞' : b.upper_tokens - 1}`, b.reviews, b.eligible_reviews, `${(100 * (b.rate ?? fit.global.rate)).toFixed(1)}%`])
  ]));
  $('summaries').append(node('p', 'Trigger if |observed cuts − expected cuts| > max(2, 75% of expected cuts). Otherwise retain greedy. Retry at T=0.7 seeds 0/1; select the closest count, with greedy winning ties. Boundary count = sections − 1. Closeness to the prior is not semantic quality.'));
  $('summaries').append(node('p', 'Gated variants keep greedy and mark unresolved when even the closest retry stays outside the band. They use the same retry pool.'));
  for (const [role, rows] of Object.entries(data.target_groups || data.target_policies)) {
    $('summaries').append(node('h2', `Target fallback · held-out ${role} (${Object.values(rows)[0].reviews} reviews)`));
    $('summaries').append(table(['Policy', 'Triggered', 'Extra calls', 'Changed', 'Changed to whole', 'Still outside band', 'Added case seconds'], Object.entries(rows).map(([k, r]) => [k, r.triggered_reviews, r.observed_extra_calls, r.observed_changed_reviews, r.observed_changed_to_whole, r.observed_still_outside_band, r.observed_extra_seconds.toFixed(2)])));
  }
  $('summaries').append(node('p', 'Full-512 trigger coverage (includes fitting reviews; not a held-out quality result): ' + Object.entries(data.target_deployment_coverage).filter(([k]) => k.endsWith('2-retry')).map(([k,r]) => `${k}: ${r.triggered_reviews} triggers, ${r.covered_triggered_reviews} with saved retries, ${r.required_extra_calls_full_bank} required calls`).join('; ') + '. Unknown outcomes are not treated as unchanged.'));
}
for (const [group, value] of Object.entries(data.groups)) {
  $('summaries').append(node('h2', `${group.replaceAll('_', ' ')} · ${value.reviews} reviews`));
  $('summaries').append(node('p', `Greedy: ${value.baseline.sections} sections; ${value.baseline.whole_reviews} whole reviews; ${value.baseline.near_all_reviews} near-all-candidate cases.`));
  $('summaries').append(table(['Temperature', 'Changed vs greedy, seeds 0 / 1 / 2', 'Any change', 'Three seeds agree', 'Near-all cases, seeds 0 / 1 / 2', 'Whole reviews, seeds 0 / 1 / 2'], Object.entries(value.temperatures).map(([t, r]) => [
    (Number(t) / 100).toFixed(1), r.changed_per_seed.join(' / '), r.any_changed_from_greedy, r.three_seeds_unanimous,
    r.near_all_per_seed.join(' / '), r.whole_per_seed.join(' / ')
  ])));
}
$('summaries').append(node('h2', 'Guarded retry replay · full 512-review primary bank'));
$('summaries').append(node('p', 'All 11 triggered primary cases were sampled; the other 501 retain their greedy result. Early-stop after first exact agreement. Flag removal is not a semantic repair score.'));
$('summaries').append(table(['Protocol / selector', 'Extra calls', 'Changed reviews', 'Flagged remaining (11 before)', 'Added recorded seconds'], Object.entries(data.policies.primary).map(([k, r]) => [k, r.extra_calls, r.changed_reviews, r.flagged_after, r.extra_recorded_seconds.toFixed(2)])));
$('summaries').append(node('p', 'A literal empty-boundary-or-near-all rule would trigger 281/512 reviews, requiring 281–562 extra calls. Zero boundaries can be the correct output for a whole review.'));
for (const [role, rows] of Object.entries(data.lower_count_policies || {})) {
  if (!Object.keys(rows).length) continue;
  $('summaries').append(node('h2', `Exploratory over-split retries · ${role}`));
  $('summaries').append(node('p', 'Trigger: ≥90% of candidates selected (≥10 candidates), OR ≥20 sections. Spend the stated retry budget even after agreement; retain an actual observed partition. Same-temperature retries: T=0.7 seeds 0/1; mixed: T=0.5 seed 0 then T=1.0 seed 1. Median/medoid/majority controls use the identical two-retry pool.'));
  $('summaries').append(table(['Policy', 'Triggers', 'Extra calls', 'Changed', 'Changed to whole', 'Added case seconds', 'Coverage'], Object.entries(rows).map(([k, r]) => [k, r.triggered_reviews, r.extra_calls, r.changed_reviews, r.selected_whole_reviews, r.extra_recorded_seconds.toFixed(2), r.exact_full_replay ? 'Complete' : `${r.covered_triggered_reviews}/${r.triggered_reviews}`])));
}
data.notes.forEach(text => $('notes').append(node('p', text)));
const viewNames = {'greedy': 'Greedy MoE', 'greedy-control': 'Fresh greedy control', 'reference-27b': '27B context reference'};
for (const c of data.conditions) if (c.key !== 'greedy-control') viewNames[c.key] = `T=${c.temperature.toFixed(1)} · seed ${c.seed}`;
for (const k of Object.keys(data.policies.primary)) viewNames[`policy:${k}`] = `Retry: ${k}`;
for (const k of Object.keys(data.lower_count_policies?.primary || {})) viewNames[`policy:${k}`] = `Over-split retry: ${k}`;
for (const k of Object.keys(data.target_policies?.primary || {})) viewNames[`policy:${k}`] = `Target retry: ${k}`;
for (const id of ['view-a', 'view-b']) for (const [key, name] of Object.entries(viewNames)) {
  const option = node('option', name); option.value = key; $(id).append(option);
}
$('view-a').value = data.target_policies ? 'policy:target:global:2-retry' : viewNames['t70-s0'] ? 't70-s0' : 't20-s0';
$('view-b').value = data.target_policies ? 'policy:target:length:2-retry' : viewNames['policy:lower:same_temperature:2-retry'] ? 'policy:lower:same_temperature:2-retry' : 't20-s1';
function result(c, key) {
  if (key === 'reference-27b') return {offsets: c.reference_27b, seconds: null, reasons: [], label: 'Context only; not semantic ground truth'};
  if (key.startsWith('policy:')) {
    const policy = c.policies[key.slice(7)];
    const screen = policy.target ? ` Target ${(100 * policy.target.rate).toFixed(1)}% ≈ ${(policy.target.expected_cuts + 1).toFixed(1)} sections; errors ${policy.baseline_error_cuts.toFixed(1)} → ${policy.selected_error_cuts.toFixed(1)} cuts; tolerance ±${policy.tolerance_cuts.toFixed(1)}. ${policy.still_flagged ? 'Still outside band.' : 'Within band.'} ${policy.rejected_outside_band ? 'Closest alternative rejected; greedy retained.' : ''}` : policy.trigger_reasons ? ` Over-split screen: ${policy.trigger_reasons.join(', ') || 'not triggered'}; selected output ${policy.still_flagged ? 'still triggers' : 'clear'}.` : '';
    return {...c.results[policy.selected_condition], label: (policy.triggered ? `${policy.extra_calls} extra call(s); selected ${viewNames[policy.selected_condition]}; ${policy.changed ? 'changed' : 'retained greedy'}` : 'Not triggered: greedy retained') + screen};
  }
  return c.results[key];
}
let visible = [], active = null;
function refresh(preferred) {
  const query = $('search').value.toLowerCase();
  visible = data.cases.filter(c => c.selection_group === $('group').value && (!query || `${c.id} ${c.title} ${c.text}`.toLowerCase().includes(query)));
  const distinct = c => new Set(data.conditions.filter(t => t.temperature > 0).map(t => JSON.stringify(c.results[t.key].offsets))).size;
  if ($('sort').value === 'variation') visible.sort((a, b) => distinct(b) - distinct(a));
  if ($('sort').value === 'length') visible.sort((a, b) => b.source_characters - a.source_characters);
  $('cases').replaceChildren(...visible.map(c => {const o = node('option', `${c.title} · ${c.review_id} · greedy ${c.results.greedy.sections} sections · ${distinct(c)} distinct sampled partitions`); o.value = c.id; return o;}));
  active = visible.some(c => c.id === preferred) ? preferred : visible[0]?.id;
  if (active) $('cases').value = active;
  render();
}
function render() {
  const c = byId.get(active);
  $('comparison').replaceChildren(); $('source').replaceChildren(); $('matrix').replaceChildren();
  if (!c) { $('title').textContent = 'No matching reviews'; $('case-info').textContent = ''; $('position').textContent = '0 matches'; return; }
  const chars = Array.from(c.text), slice = (a, b) => chars.slice(a, b).join('');
  $('title').textContent = `${c.title} · review ${c.review_id}`;
  $('position').textContent = `${visible.findIndex(r => r.id === c.id) + 1} / ${visible.length}`;
  $('case-info').textContent = `${c.selection_group} · ${chars.length} characters · greedy triggers: ${c.results.greedy.reasons.join(', ') || 'none'}`;
  const temperatures = data.conditions.filter(r => r.temperature > 0 && r.seed === 0).map(r => String(Math.round(r.temperature * 100)));
  const matrix = table(['Temperature', 'Seed 0 sections', 'Seed 1 sections', 'Seed 2 sections'], temperatures.map(t => [Number(t) / 100, ...[0, 1, 2].map(seed => c.results[`t${t}-s${seed}`].sections)]));
  $('matrix').append(matrix);
  const keys = ['greedy', $('view-a').value, $('view-b').value], values = keys.map(k => result(c, k));
  const cuts = [...new Set(values.flatMap(r => r.offsets))].sort((a, b) => a - b);
  let start = 0;
  for (const end of cuts) {
    $('source').append(document.createTextNode(slice(start, end)));
    $('source').append(node('span', ` [${end}: ${values.map((r, i) => r.offsets.includes(end) ? ['G', 'A', 'B'][i] : '').filter(Boolean).join('+')}] `, 'cut'));
    start = end;
  }
  $('source').append(document.createTextNode(slice(start)));
  values.forEach((r, index) => {
    const card = node('section', undefined, 'card');
    card.append(node('h3', viewNames[keys[index]]));
    card.append(node('p', `${r.offsets.length + 1} sections${r.seconds === null ? '' : ` · ${r.seconds.toFixed(3)} recorded seconds`}`));
    card.append(node('p', r.label || '', 'muted'));
    card.append(node('p', `Original guarded-rule diagnostics: ${r.reasons.join(', ') || 'none'}`, 'flags'));
    const points = [0, ...r.offsets, chars.length];
    for (let i = 0; i < points.length - 1; i++) {
      const chunk = node('div', undefined, 'chunk');
      chunk.append(node('span', `${i + 1} · offsets ${points[i]}–${points[i + 1]}`, 'offset'));
      chunk.append(document.createTextNode(slice(points[i], points[i + 1]))); card.append(chunk);
    }
    $('comparison').append(card);
  });
  history.replaceState(null, '', `#case-${encodeURIComponent(c.id)}`);
}
for (const id of ['group', 'search', 'sort']) $(id).addEventListener(id === 'search' ? 'input' : 'change', () => refresh(active));
for (const id of ['view-a', 'view-b']) $(id).addEventListener('change', render);
$('cases').addEventListener('change', () => {active = $('cases').value; render();});
function move(direction) {if (!visible.length) return; const i = visible.findIndex(c => c.id === active); active = visible[(i + direction + visible.length) % visible.length].id; $('cases').value = active; render();}
$('previous').addEventListener('click', () => move(-1)); $('next').addEventListener('click', () => move(1));
function navigateFromHash() {
  let id;
  try { id = decodeURIComponent(location.hash.replace(/^#case-/, '')); } catch { return; }
  if (!byId.has(id)) return;
  $('group').value = byId.get(id).selection_group;
  $('search').value = '';
  refresh(id);
  return true;
}
window.addEventListener('hashchange', navigateFromHash);
if (!navigateFromHash()) refresh();
