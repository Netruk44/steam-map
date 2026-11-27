import assert from 'node:assert/strict';
import { loadSharedData, fetchAppJson } from '../modules/network.js';
import { createFilterLoader } from '../modules/filters-core.js';
import { State } from '../modules/state.js';

const requested = [];
globalThis.fetch = async url => {
  requested.push(url);
  const year = url.includes('/2025/') ? 2025 : 2026;
  let value = { year };
  if (url.endsWith('/shared.json')) value = { 10: { label: 'Puzzle', total_reviews: year } };
  if (url.endsWith('/manifest.json')) value = { version: 1, categories: { years: { url: 'filter-years.abc.json' } } };
  if (url.endsWith('filter-years.abc.json')) value = { version: 1, kind: 'years', values: { 10: [year, 'released'] } };
  return { ok: true, json: async () => value };
};

for (const year of [2026, 2025, 2026]) {
  const root = `./data/${year}/snapshot-0`;
  State.sharedByAppId = await loadSharedData(root);
  State.dataRoot = root;
  State.appDataCache = new Map();
  assert.equal(State.sharedByAppId.get('10').total_reviews, year);
  assert.equal((await fetchAppJson(10)).year, year);
  const filters = createFilterLoader(fetch, root);
  assert.deepEqual((await filters('years')).get('10'), [year, 'released']);
  assert.equal(await loadSharedData(root), State.sharedByAppId);
}
assert.equal(requested.length, 12);
