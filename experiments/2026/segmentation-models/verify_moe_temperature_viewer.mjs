import vm from 'node:vm';

export function verifyViewer(source, payload) {
  class Element {
    constructor(tag, text = '') {this.tagName = tag; this._text = text; this.children = []; this.value = ''; this.listeners = {};}
    set textContent(value) {this._text = String(value); this.children = [];}
    get textContent() {return this._text + this.children.map(c => c.textContent).join('');}
    append(...children) {this.children.push(...children);}
    replaceChildren(...children) {this._text = ''; this.children = children;}
    addEventListener(type, callback) {this.listeners[type] = callback;}
  }
  const ids = ['data', 'summaries', 'notes', 'group', 'search', 'sort', 'cases', 'comparison', 'source', 'matrix', 'title', 'position', 'case-info', 'view-a', 'view-b', 'previous', 'next'];
  const elements = new Map(ids.map(id => [id, new Element('div')]));
  elements.get('data').textContent = JSON.stringify(payload);
  elements.get('group').value = 'targeted_primary'; elements.get('sort').value = 'source';
  const location = {hash: ''};
  const windowListeners = {};
  const context = vm.createContext({document: {getElementById: id => elements.get(id), createElement: tag => new Element(tag),
    createTextNode: text => new Element('#text', text)}, window: {addEventListener: (event, fn) => {windowListeners[event] = fn;}},
    location, history: {replaceState: (_s, _t, hash) => {location.hash = hash;}}});
  new vm.Script(source).runInContext(context);
  let checks = 0;
  const views = ['greedy', ...payload.conditions.map(c => c.key), 'reference-27b', ...Object.keys(payload.policies.primary).map(k => 'policy:' + k), ...Object.keys(payload.lower_count_policies?.primary || {}).map(k => 'policy:' + k), ...Object.keys(payload.target_policies?.primary || {}).map(k => 'policy:' + k)];
  function expected(c, key) {
    if (key === 'reference-27b') return c.reference_27b;
    if (key.startsWith('policy:')) return c.policies[key.slice(7)].offsets;
    return c.results[key].offsets;
  }
  for (const review of payload.cases) {
    elements.get('group').value = review.selection_group;
    vm.runInContext(`refresh(${JSON.stringify(review.id)})`, context);
    for (let view = 0; view < views.length; view++) {
      const chosen = ['greedy', views[view], views[(view + 1) % views.length]];
      elements.get('view-a').value = chosen[1]; elements.get('view-b').value = chosen[2];
      vm.runInContext('render()', context);
      const cards = elements.get('comparison').children;
      if (cards.length !== 3) throw new Error('Missing comparison cards');
      cards.forEach((card, index) => {
        const chunks = card.children.filter(e => e.className === 'chunk');
        const offsets = expected(review, chosen[index]);
        const points = [0, ...offsets, Array.from(review.text).length];
        if (chunks.length !== points.length - 1) throw new Error('Wrong section count: ' + review.id);
        let complete = '';
        chunks.forEach((chunk, i) => {
          const text = chunk.children.filter(e => e.tagName === '#text').map(e => e.textContent).join('');
          const wanted = Array.from(review.text).slice(points[i], points[i + 1]).join('');
          if (text !== wanted) throw new Error('Unicode boundary mismatch: ' + review.id);
          complete += text;
        });
        if (complete !== review.text) throw new Error('Source coverage mismatch');
        checks++;
      });
      const original = elements.get('source').children.filter(e => e.tagName === '#text').map(e => e.textContent).join('');
      if (original !== review.text) throw new Error('Shared source markers changed text');
    }
  }
  elements.get('search').value = '__no_such_review_ab3c56__'; vm.runInContext('refresh(); move(1); move(-1)', context);
  if (elements.get('comparison').children.length || elements.get('title').textContent !== 'No matching reviews') throw new Error('Empty filter failed');
  elements.get('search').value = '';
  for (const group of ['targeted_primary', 'ordinary_control', 'stress']) for (const sort of ['source', 'variation', 'length']) {
    elements.get('group').value = group; elements.get('sort').value = sort; vm.runInContext('refresh(); move(1); move(-1)', context);
  }
  for (const review of payload.cases) {
    elements.get('search').value = '__no_match__';
    location.hash = '#case-' + review.id;
    windowListeners.hashchange();
    if (elements.get('cases').value !== review.id || elements.get('group').value !== review.selection_group || elements.get('search').value) throw new Error('Case link navigation failed');
  }
  return {status: 'passed', reviews: payload.cases.length, available_views: views.length, rendered_cards_checked: checks,
    all_sample_and_policy_unicode_offsets_verified: true, empty_filters_and_navigation_verified: true, case_links_verified: true,
    note: 'Mock DOM verification, not browser visual QA.'};
}
