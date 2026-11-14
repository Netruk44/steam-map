// Run with: node --experimental-default-type=module 12_plotly-map/tests/map-markers.test.mjs
import assert from 'node:assert/strict';
import { initImagePopover } from '../modules/ui-popover.js';
import { defaultFilters } from '../modules/filters-core.js';
import { State } from '../modules/state.js';
import { TRACE } from '../modules/config.js';
import { buildPlotTraces, recomputeBaseStyles, initPlot, applySearch, resetStyles,
  updateReferenceMarkers, wirePlotClickHandler, selectPointByIndex } from '../modules/plot.js';
import { initUiRenderer, resetSelectionUi } from '../modules/ui-renderer.js';
import { normalizeReferences, loadReferences, saveReferences } from '../modules/reference-store.js';

export async function runMarkerTests() {
  const calls = [];
  const events = {};
  const plot = { on: (name, handler) => { events[name] = handler; } };
  const previous = { Plotly: globalThis.Plotly, document: globalThis.document, Event: globalThis.Event, window: globalThis.window };
  globalThis.Plotly = { restyle: (_plot, update, traces) => { calls.push({update, trace: traces[0]}); } };
  globalThis.Event = class Event { constructor(type) { this.type = type; } };
  globalThis.window = { addEventListener() {} };
  globalThis.document = { dispatchEvent() {}, addEventListener() {},
    createElement: () => element(), body: { appendChild() {} } };
  const element = () => ({ textContent: '', innerHTML: '', disabled: false, hidden: false,
    classList: { remove() {} }, setAttribute() {}, appendChild() {} });
  initUiRenderer(Object.fromEntries(['banner', 'bannerTitle', 'bannerDetail', 'bannerPlatforms',
    'bannerImages', 'bannerMeta', 'bannerTags', 'openLinkBtn'].map(key => [key, element()])));
  initImagePopover({bannerEl: element()});
  initPlot({ plotDiv: plot });
  try {
    Object.assign(State, { filters: defaultFilters(), visibleIndices: null, visibleSet: null, xs: [0, 0, 0], ys: [0, 0, 0], appids: [90, 10, 30],
      labels: ['Background', 'Target one', 'Target two'], labelsLower: ['background', 'target one', 'target two'],
      totalReviews: [100, 100, 100], reviewScores: [90, 90, 90], n: 3,
      references: [{appid: '30', label: 'Target two', symbol: 'diamond', color: '#ffcc33'}],
      plotInitialized: true, datasetLoading: false, selectedIndex: null, lastQuery: '' });
    recomputeBaseStyles();
    const traces = buildPlotTraces();
    assert.equal(traces.length, 4);
    assert.ok(traces.every(trace => trace.type === 'scattergl'));
    assert.deepEqual(traces[TRACE.references].customdata, ['30']);
    assert.deepEqual(traces[TRACE.references].marker.symbol, ['diamond']);
    applySearch('target');
    assert.deepEqual(State.searchResults, [1, 2]);
    assert.deepEqual(calls.findLast(call => call.trace === TRACE.search).update.customdata, [['10', '30']]);
    assert.deepEqual(calls.findLast(call => call.trace === TRACE.search).update.x, [[0, 0]]);
    assert.ok(!calls.some(call => call.trace === TRACE.references));
    applySearch('no match');
    assert.deepEqual(calls.findLast(call => call.trace === TRACE.search).update.x, [[]]);
    applySearch('t');
    assert.deepEqual(State.searchResults, []);
    assert.deepEqual(State.currentSizes, State.baseSizes);
    resetStyles();
    assert.equal(State.references.length, 1);

    // A foreground trace index is local to that trace, not the dataset.
    wirePlotClickHandler();
    let finish;
    State.appDataCache.set(30, new Promise(resolve => { finish = resolve; }));
    await events.plotly_click({points: [{pointIndex: 0, customdata: '30', curveNumber: TRACE.references}]});
    assert.equal(State.selectedIndex, 2);
    const requestId = State.selectionRequestId;
    resetSelectionUi();
    assert.ok(State.selectionRequestId > requestId);
    finish({});
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(State.selectedIndex, null, 'late details must not restore a cleared selection');
    await selectPointByIndex(0.5);
    assert.equal(State.selectedIndex, null);

    // Reordered and missing games must resolve by app ID and retain stored pins.
    State.appids = [30, 90]; State.xs = [7, 9]; State.ys = [8, 10];
    State.labels = ['Moved target', 'Background']; State.n = 2;
    recomputeBaseStyles(); updateReferenceMarkers();
    assert.deepEqual(calls.at(-1).update.x, [[7]]);
    State.appids = [90]; State.n = 1;
    recomputeBaseStyles(); updateReferenceMarkers();
    assert.deepEqual(calls.at(-1).update.x, [[]]);
    assert.equal(State.references.length, 1);

    let saved;
    const storage = {setItem: (_key, value) => { saved = value; }, getItem: () => saved};
    saveReferences(storage, State.references);
    assert.deepEqual(loadReferences(storage), State.references);
    assert.deepEqual(loadReferences({getItem: () => '{invalid'}), []);
    assert.deepEqual(loadReferences({getItem: () => {throw Error('disabled');}}), []);
    assert.deepEqual(normalizeReferences({version: 2, references: State.references}), []);
    const normalized = normalizeReferences({version: 1, references: [null,
      {appid: '30', color: 'bad', symbol: 'bad'}, {appid: 30}, {appid: 'oops'}]});
    assert.equal(normalized.length, 1);
    assert.equal(normalized[0].color, '#ffcc33');
    assert.equal(normalized[0].symbol, 'star');
    assert.throws(() => saveReferences({setItem: () => {throw Error('quota');}}, []));
    return 'Passed: trace identity, search/reset, stale selection, dataset remapping, and pin storage';
  } finally {
    globalThis.Plotly = previous.Plotly;
    globalThis.document = previous.document;
    globalThis.Event = previous.Event;
    globalThis.window = previous.window;
    State.plotInitialized = false;
  }
}

console.log(await runMarkerTests());
