// Run with node --experimental-default-type=module 12_plotly-map/tests/filters.test.mjs
import assert from 'node:assert/strict';
import { defaultFilters, matchesFilters, decodeFilterIndex, createFilterLoader } from '../modules/filters-core.js';
import { State } from '../modules/state.js';
import { initPlot, buildPlotTraces, recomputeBaseStyles, applySearch, refreshFilteredPlot } from '../modules/plot.js';
import { TRACE } from '../modules/config.js';

const raw = {
  years: {version: 1, kind: 'years', values: {'10': [2020, 'released'], '20': [2020, 'upcoming'], '30': [null, 'unknown'], '40': [2010, 'released']}},
  platforms: {version: 1, kind: 'platforms', values: {'10': 5, '20': 1, '30': null, '40': 2}},
  tags: {version: 1, kind: 'tags', tags: [['a', 'Action', [10,20]], ['s', 'Strategy', [10,40]], ['h', 'Horror', [20]]]}
};
const indexes = Object.fromEntries(Object.entries(raw).map(([kind, value]) => [kind, decodeFilterIndex(value, kind)]));
const f = defaultFilters();
const results = () => [10,20,30,40].filter(id => matchesFilters(id, f, indexes));
assert.deepEqual(results(), [10,20,30,40]);
f.from = 2020; f.to = 2020;
assert.deepEqual(results(), [10]);
f.upcoming = true;
assert.deepEqual(results(), [10,20]);
f.unknownYears = true;
assert.deepEqual(results(), [10,20,30]);
f.platforms = [1,4]; f.platformMode = 'all';
assert.deepEqual(results(), [10]);
f.platformMode = 'any';
assert.deepEqual(results(), [10,20]);
f.tags = ['a','s'];
assert.deepEqual(results(), [10]);
f.tagMode = 'any'; f.excludedTags = ['h'];
assert.deepEqual(results(), [10]);
f.excludedTags = ['a'];
assert.deepEqual(results(), []);
assert.throws(() => matchesFilters(10, f, {}), /not loaded/);
assert.throws(() => decodeFilterIndex({...raw.years, version:2}, 'years'));
assert.throws(() => decodeFilterIndex({...raw.platforms, values: {'10': 8}}, 'platforms'));

// No fetches until requested; coalesce manifest and category requests; retry errors.
const requested = [];
let fail = true;
const loader = createFilterLoader(async url => {
  requested.push(url);
  if (url.endsWith('manifest.json')) return {ok:true, json:async () => ({version:1, categories: Object.fromEntries(['years','platforms','tags'].map(kind => [kind, {url:`filter-${kind}.abcdef.json`}]))})};
  const kind = url.match(/filter-(\w+)\./)[1];
  if (kind === 'tags' && fail) { fail = false; return {ok:false, status:503}; }
  return {ok:true, json:async () => raw[kind]};
});
assert.equal(requested.length, 0);
const [one,two] = await Promise.all([loader('years'), loader('years')]);
assert.equal(one, two);
await loader('platforms');
assert.equal(requested.filter(url => url.endsWith('manifest.json')).length, 1);
assert.equal(requested.filter(url => url.includes('filter-years')).length, 1);
assert.equal(requested.filter(url => url.includes('filter-tags')).length, 0);
await assert.rejects(loader('tags'), /503/);
await loader('tags');
assert.equal(requested.filter(url => url.includes('filter-tags')).length, 2);
await loader('tags');
assert.equal(requested.length, 5);

// Physically omit filtered games in every trace; preserve dataset identity.
let manifestFailures = 0;
const manifestRetry = createFilterLoader(async url => {
  if (url.endsWith('manifest.json') && manifestFailures++ === 0) throw Error('offline');
  return {ok:true, json:async () => url.endsWith('manifest.json') ?
    {version:1, categories:{years:{url:'filter-years.abcdef.json'}}} : raw.years};
});
await assert.rejects(manifestRetry('years'), /offline/);
assert.equal((await manifestRetry('years')).get('10')[0], 2020);

const calls = [];
const camera = [];
globalThis.Plotly = {relayout: (_plot, update) => camera.push(update), restyle: (_plot, update, traces) => {calls.push({update, trace:traces[0]});}};
Object.assign(State, {n:4, xs:[0,0,0,0], ys:[1,1,1,1], appids:[40,30,20,10],
  labels:['Target old','Target unknown','Target upcoming','Target released'], labelsLower:[],
  totalReviews:[100,100,100,100], reviewScores:[9,9,9,9], lastQuery:'', selectedIndex:null,
  filters: {...defaultFilters(), from:2020, to:2020}, filterIndexes:indexes,
  visibleIndices:[3], visibleSet:new Set([3]),
  references:[{appid:'40',color:'#ffffff',symbol:'star'}], plotInitialized:true});
initPlot({plotDiv:{_fullLayout:{xaxis:{range:[-5,5]},yaxis:{range:[-3,3]}}}}); recomputeBaseStyles();
let traces = buildPlotTraces();
assert.deepEqual(traces[TRACE.background].customdata, ['10']);
assert.equal(traces[TRACE.background].marker.color.length, 1);
assert.deepEqual(traces[TRACE.references].customdata, ['40']);
applySearch('target');
assert.equal(State.hiddenSearchCount, 3);
assert.deepEqual(State.searchResults, [3]);
assert.deepEqual(calls.findLast(call=>call.trace===TRACE.search).update.customdata, [['10']]);
State.filters.keepPins = false;
traces = buildPlotTraces();
assert.deepEqual(traces[TRACE.references].customdata, []);
State.visibleIndices=[]; State.visibleSet=new Set(); refreshFilteredPlot();
assert.deepEqual(calls.findLast(call=>call.trace===TRACE.background).update.x, [[]]);
assert.deepEqual(State.searchResults, []);
assert.deepEqual(camera.at(-1), {'xaxis.range':[-5,5], 'yaxis.range':[-3,3], 'xaxis.autorange':false, 'yaxis.autorange':false});
State.visibleIndices=null; State.visibleSet=null; refreshFilteredPlot();
assert.equal(State.searchResults.length, 4);
console.log('Passed: filter combinations, unknown data, lazy loading/cache/retry, and map/search/pin integration');
