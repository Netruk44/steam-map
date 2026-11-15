// Lightweight DOM behavior checks for our generated scripts, without a browser,
// network, or third-party packages. This does not check visual layout.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const filename = process.argv[2];
if (!filename) throw new Error('Usage: node check_report_ui.cjs <generated index.html>');
const html = fs.readFileSync(filename, 'utf8');
const payload = html.match(/<script id="report-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const data = JSON.parse(payload);
const nodes = {};
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.listeners = {}; this._text = ''; this._value = null; this.open = false; }
  set id(value) { this._id = value; nodes[value] = this; }
  get id() { return this._id; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => typeof child === 'string' ? child : child.textContent).join(''); }
  get options() { return this.children.filter(child => child.tag === 'option'); }
  get value() {
    if (this.tag !== 'select') return this._value || '';
    if (this._value === null) return this.options.length ? this.options[0].value : '';
    return this.options.some(option => option.value === this._value) ? this._value : '';
  }
  set value(value) { this._value = String(value); }
  append(...children) { this.children.push(...children); }
  prepend(...children) { this.children.unshift(...children); }
  replaceChildren(...children) { this.children = children; this._text = ''; if (this.tag === 'select') this._value = null; }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  setAttribute(name, value) { this[name] = value; }
  click() { if (this.listeners.click) this.listeners.click(); }
  fire(name) { assert.ok(this.listeners[name], `Missing ${name} listener on ${this.id}`); this.listeners[name](); }
}
for (const id of ['report-data','anchor','method','k','change-filter','search','overview','columns','judgment-fields','notes','saved','save','export','reveal','judgments','scope','provenance']) {
  const node = new Element(['anchor','method','k','change-filter'].includes(id) ? 'select' : 'div'); node.id = id;
}
function option(select, value) { const node = new Element('option'); node.value = value; nodes[select].append(node); }
option('k','10'); option('k','20');
for (const value of ['membership','rank','all']) option('change-filter', value);
nodes['report-data'].textContent = payload;
const storage = new Map();
let downloaded = null;
const document = {getElementById: id => nodes[id], createElement: tag => new Element(tag)};
vm.runInNewContext(script, {
  document, console, JSON, Date,
  localStorage: {getItem: key => storage.get(key) || null, setItem: (key, value) => storage.set(key, value)},
  Blob: class {constructor(parts) { downloaded = parts.join(''); }},
  URL: {createObjectURL: () => 'unit-test-download', revokeObjectURL: () => {}},
  setTimeout: callback => callback(),
});
const expectedCount = (filter, k) => data.anchors.filter(id => {
  const change = data.comparisons[String(id)][nodes.method.value][String(k)];
  return filter === 'all' || change.added.length || (filter === 'rank' && change.rows.some(row => row.rank_change));
}).length;
assert.equal(nodes.method.value, data.initial_method);
assert.equal(nodes.anchor.options.length, expectedCount('membership', 10));
assert.equal(nodes.judgments.open, false);
assert.equal(nodes.method.options.length, data.methods.length - 1);
if (nodes.anchor.value) assert.equal(nodes.columns.children.length, 2);
nodes.k.value = '20'; nodes.k.fire('change');
assert.equal(nodes.anchor.options.length, expectedCount('membership', 20));
if (nodes.anchor.value) {
  for (const panel of nodes.columns.children) {
    const table = panel.children.find(child => child.tag === 'table');
    assert.equal(table.children.find(child => child.tag === 'tbody').children.length, Math.min(20, data.candidate_count - 1));
  }
}
nodes['change-filter'].value = 'rank'; nodes['change-filter'].fire('change');
assert.equal(nodes.anchor.options.length, expectedCount('rank', 20));
nodes['change-filter'].value = 'all'; nodes['change-filter'].fire('change');
assert.equal(nodes.anchor.options.length, data.anchors.length);
nodes.search.value = 'A-search-that-matches-no-title-999999999'; nodes.search.fire('input');
assert.equal(nodes.anchor.options.length, 0);
assert.ok(nodes.overview.textContent.includes('No anchors match'));
nodes.search.value = ''; nodes.search.fire('input');
nodes.reveal.click();
assert.ok(nodes.method.options.some(option => option.textContent.includes(' · ')));
nodes.judgments.open = true;
nodes.notes.value = 'Behavior test only; not a human quality judgment.';
nodes['judge-mechanics'].value = data.reference;
nodes.save.click();
assert.ok([...storage.values()].some(value => value.includes('Behavior test only')));
nodes.reveal.click(); nodes.save.click(); nodes.export.click();
const exported = JSON.parse(downloaded);
assert.ok(exported.judgments.some(item => item.method_names_revealed && item.notes.includes('Behavior test only')));
assert.equal(exported.report_id, data.report_id);
console.log(`Report behavior passed: ${data.methods.length} methods, ${data.anchors.length} anchors, filters, top-k, evidence, reveal, save, export.`);
