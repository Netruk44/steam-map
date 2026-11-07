// Model-independent DOM smoke test; no browser visual inspection is claimed.
import vm from 'node:vm';

export function verifyViewer(source, payload) {
  class Element {
    constructor(tag, text = '') { this.tagName = tag; this.children = []; this._text = text; this.value = ''; this.checked = false; this.listeners = {}; }
    set textContent(value) { this._text = String(value); this.children = []; }
    get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this._text = ''; this.children = children; }
    addEventListener(type, callback) { this.listeners[type] = callback; }
  }
  const elements = new Map();
  for (const id of ['data', 'summaries', 'provenance', 'role', 'search', 'flagged', 'sort', 'cases', 'comparison', 'source', 'position', 'title', 'case-info', 'previous', 'next']) elements.set(id, new Element('div'));
  elements.get('data').textContent = JSON.stringify(payload);
  elements.get('role').value = 'primary';
  elements.get('sort').value = 'source';
  const location = {hash: ''};
  const context = vm.createContext({document: {getElementById: id => elements.get(id), createElement: tag => new Element(tag),
    createTextNode: text => new Element('#text', text)}, location,
    history: {replaceState: (_state, _title, hash) => { location.hash = hash; }}});
  new vm.Script(source).runInContext(context);
  let partitions = 0;
  for (const review of payload.cases) {
    elements.get('role').value = review.role;
    vm.runInContext(`refresh(${JSON.stringify(review.id)})`, context);
    const cards = elements.get('comparison').children;
    if (cards.length !== 3) throw new Error('Missing model cards: ' + review.id);
    for (let index = 0; index < cards.length; index++) {
      const chunks = cards[index].children.filter(c => c.className === 'chunk');
      const text = chunks.map(c => c.children.filter(v => v.tagName === '#text').map(v => v.textContent).join('')).join('');
      const key = payload.model_order[index];
      if (text !== review.text || chunks.length !== review.models[key].offsets.length + 1) throw new Error('Rendered source coverage differs: ' + review.id + ' ' + key);
      const points = [0, ...review.models[key].offsets, Array.from(review.text).length];
      for (let chunk = 0; chunk < chunks.length; chunk++) {
        const visible = chunks[chunk].children.filter(v => v.tagName === '#text').map(v => v.textContent).join('');
        const expected = Array.from(review.text).slice(points[chunk], points[chunk + 1]).join('');
        if (visible !== expected) throw new Error('Unicode source offset differs: ' + review.id);
      }
      partitions++;
    }
    const source = elements.get('source').children.filter(c => c.tagName === '#text').map(c => c.textContent).join('');
    if (source !== review.text) throw new Error('Original-source marker view changed text: ' + review.id);
  }
  elements.get('search').value = '__no_such_review_7b93a21__';
  vm.runInContext('refresh()', context);
  if (elements.get('comparison').children.length || elements.get('title').textContent !== 'No matching reviews') throw new Error('Empty filter state failed');
  vm.runInContext('move(1); move(-1)', context);
  elements.get('search').value = '';
  for (const role of ['primary', 'stress']) for (const sort of ['source', 'difference', 'length']) {
    elements.get('role').value = role;
    elements.get('sort').value = sort;
    elements.get('flagged').checked = true;
    vm.runInContext('refresh(); move(1); move(-1)', context);
  }
  return {status: 'passed', reviews: payload.cases.length, rendered_model_partitions: partitions,
    unicode_offsets_and_lossless_visible_source: true, empty_filter_and_navigation: true,
    role_sort_and_flagged_controls: true, note: 'Mock DOM verification; not browser visual QA.'};
}
