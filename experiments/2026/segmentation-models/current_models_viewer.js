'use strict';
const data = JSON.parse(document.getElementById('data').textContent);
const keys = data.model_order;
const byId = new Map(data.cases.map(c => [c.id, c]));
const $ = id => document.getElementById(id);
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function table(headers, values) {
  const result = node('table');
  const head = node('tr');
  headers.forEach(value => head.append(node('th', value)));
  result.append(head);
  values.forEach(row => {
    const tr = node('tr');
    row.forEach(value => tr.append(node('td', String(value))));
    result.append(tr);
  });
  return result;
}
for (const role of ['primary', 'stress']) {
  $('summaries').append(node('h2', role === 'primary' ? 'Primary · 512 uniformly drawn reviews' : 'Separate diagnostics · 32 long/Unicode reviews'));
  $('summaries').append(table(['Model', 'Sections', 'Whole reviews', 'Median section chars', 'Near-all candidates', 'Many short sections', '≥3× reference sections', 'Mean recorded s/review'], keys.map(key => {
    const row = data.roles[role].models[key];
    return [data.models[key].name, row.sections, row.whole_reviews, row.median_trimmed_section_characters,
      row.flag_counts.near_all_candidates, row.flag_counts.many_short_sections,
      row.flag_counts.many_more_sections_than_27b, row.mean_recorded_seconds_per_review.toFixed(3)];
  })));
  $('summaries').append(table(['Pair', 'Exact review partitions', 'Boundary-offset F1 agreement'], Object.entries(data.roles[role].pairs).map(([pair, value]) => [
    pair.replace('_vs_', ' vs '), `${value.exact_reviews}/${value.reviews} (${(100 * value.exact_fraction).toFixed(1)}%)`, `${(100 * value.micro_boundary_f1).toFixed(1)}%`
  ])));
}
data.notes.forEach(text => $('provenance').append(node('p', text)));
keys.forEach(key => {
  const model = data.models[key];
  $('provenance').append(node('p', `${model.name}: ${model.checkpoint.repository} @ ${model.checkpoint.revision}. Native chat template SHA256 ${model.native_chat_template_sha256}.`));
});
$('provenance').append(node('pre', JSON.stringify(data.thresholds, null, 2)));
let visible = [];
let active = null;
const flagNames = {near_all_candidates: 'selects nearly every candidate', many_short_sections: 'many short sections',
  many_more_sections_than_27b: 'at least 3× the reference section count', whole_vs_split_27b: 'whole where the reference has ≥4 sections'};
function refresh(preferred) {
  const query = $('search').value.toLowerCase();
  visible = data.cases.filter(c => c.role === $('role').value &&
    (!query || `${c.title} ${c.id} ${c.text}`.toLowerCase().includes(query)) &&
    (!$('flagged').checked || keys.some(key => c.models[key].diagnostics.flags.length)));
  if ($('sort').value === 'difference') visible.sort((a, b) => {
    const spread = c => Math.max(...keys.map(k => c.models[k].diagnostics.sections)) - Math.min(...keys.map(k => c.models[k].diagnostics.sections));
    return spread(b) - spread(a);
  });
  if ($('sort').value === 'length') visible.sort((a, b) => b.source_characters - a.source_characters);
  $('cases').replaceChildren(...visible.map(c => {
    const option = node('option', `${c.title} · ${c.review_id} · ${keys.map(k => c.models[k].diagnostics.sections).join(' / ')} sections (9B / 27B / MoE)`);
    option.value = c.id;
    return option;
  }));
  active = visible.some(c => c.id === preferred) ? preferred : visible[0]?.id;
  if (active) $('cases').value = active;
  render();
}
function render() {
  const c = byId.get(active);
  $('comparison').replaceChildren();
  $('source').replaceChildren();
  if (!c) {
    $('title').textContent = 'No matching reviews';
    $('case-info').textContent = '';
    $('position').textContent = '0 matches';
    return;
  }
  $('position').textContent = `${visible.findIndex(r => r.id === c.id) + 1} / ${visible.length}`;
  // Saved offsets count Python Unicode code points, not UTF-16 code units.
  const characters = Array.from(c.text);
  const sourceSlice = (start, end) => characters.slice(start, end).join('');
  $('title').textContent = `${c.title} · review ${c.review_id}`;
  $('case-info').textContent = `${c.role} set · ${characters.length} characters · ${c.source_tokens} source tokens (fixed embedding tokenizer)`;
  const cuts = [...new Set(keys.flatMap(key => c.models[key].offsets))].sort((a, b) => a - b);
  let start = 0;
  for (const end of cuts) {
    $('source').append(document.createTextNode(sourceSlice(start, end)));
    const labels = keys.filter(k => c.models[k].offsets.includes(end)).map(k => k === 'qwen35-9b' ? '9B' : k === 'qwen38-27b' ? '27B' : 'MoE');
    $('source').append(node('span', ` [${end}: ${labels.join('+')}] `, 'cut'));
    start = end;
  }
  $('source').append(document.createTextNode(sourceSlice(start)));
  for (const key of keys) {
    const row = c.models[key];
    const card = node('section', undefined, 'card');
    card.append(node('h3', data.models[key].name));
    card.append(node('p', `${row.diagnostics.sections} sections · ${row.diagnostics.candidate_count} candidates · ${(100 * (row.diagnostics.candidate_fraction || 0)).toFixed(1)}% selected · ${row.seconds.toFixed(3)} recorded seconds`));
    card.append(node('p', row.diagnostics.flags.map(flag => flagNames[flag]).join('; ') || 'No heuristic flags', 'flags'));
    const points = [0, ...row.offsets, characters.length];
    for (let i = 0; i < points.length - 1; i++) {
      const chunk = node('div', undefined, 'chunk');
      chunk.append(node('span', `${i + 1} · offsets ${points[i]}–${points[i + 1]}`, 'offset'));
      chunk.append(document.createTextNode(sourceSlice(points[i], points[i + 1])));
      card.append(chunk);
    }
    $('comparison').append(card);
  }
  history.replaceState(null, '', `#case-${encodeURIComponent(c.id)}`);
}
for (const id of ['role', 'search', 'flagged', 'sort']) $(id).addEventListener(id === 'search' ? 'input' : 'change', () => refresh(active));
$('cases').addEventListener('change', () => { active = $('cases').value; render(); });
function move(direction) {
  const index = visible.findIndex(c => c.id === active);
  if (!visible.length) return;
  active = visible[(index + direction + visible.length) % visible.length].id;
  $('cases').value = active;
  render();
}
$('previous').addEventListener('click', () => move(-1));
$('next').addEventListener('click', () => move(1));
const initial = decodeURIComponent(location.hash.replace(/^#case-/, ''));
if (byId.has(initial)) $('role').value = byId.get(initial).role;
refresh(initial);
