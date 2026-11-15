import { State } from './state.js';
import { defaultFilters, activeFilterCount, createFilterLoader, matchesFilters } from './filters-core.js';
import { refreshFilteredPlot } from './plot.js';
import { renderReferences } from './references.js';
import { renderSearchResults } from './search-results.js';

const $ = id => document.getElementById(id);
const load = createFilterLoader();
const loading = new Set();

export function refreshFilters({ renderPlot = true } = {}) {
  const active = activeFilterCount(State.filters);
  State.visibleIndices = active ? State.appids.flatMap((appid, i) => matchesFilters(appid, State.filters, State.filterIndexes) ? [i] : []) : null;
  State.visibleSet = State.visibleIndices == null ? null : new Set(State.visibleIndices);
  if (!$('filters-count')) return;
  $('filters-count').textContent = `Showing ${(State.visibleIndices?.length ?? State.n).toLocaleString()} of ${State.n.toLocaleString()} games`;
  $('filters-empty').hidden = !State.n || State.visibleIndices?.length !== 0;
  $('filters-button-count').textContent = `(${active})`;
  $('filters-btn').setAttribute('aria-label', `Filters (${active} active)`);
  $('filters-btn').title = `Filters (${active} active)`;
  $('filters-keep-pins').checked = State.filters.keepPins;
  const chips = $('filter-chips');
  chips.replaceChildren();
  const f = State.filters;
  const addChip = (text, remove) => {
    const button = document.createElement('button');
    button.textContent = `${text} ×`;
    button.setAttribute('aria-label', `Remove filter: ${text}`);
    button.addEventListener('click', remove);
    chips.append(button);
  };
  if (f.from != null || f.to != null) addChip(`Year ${f.from ?? 'Any'}–${f.to ?? 'Any'}`, () => {
    f.from = f.to = null;
    $('filter-from').value = $('filter-to').value = '';
    $('filter-from').setCustomValidity(''); $('filter-to').setCustomValidity('');
    $('filter-year-error').textContent = '';
    refreshFilters();
  });
  if (f.platforms.length) addChip(`${f.platformMode}: ${f.platforms.map(bit => ({1:'Windows',2:'macOS',4:'Linux'})[bit]).join(', ')}`, () => {
    f.platforms = [];
    document.querySelectorAll('[name="filter-platform"]').forEach(input => { input.checked = false; });
    refreshFilters();
  });
  for (const [key, label] of [['tags', 'Tag'], ['excludedTags', 'Exclude']]) {
    for (const id of f[key]) addChip(`${label}: ${State.filterIndexes.tags.get(id).name}`, () => {
      f[key] = f[key].filter(tag => tag !== id);
      renderTagOptions(); refreshFilters();
    });
  }
  if (renderPlot && !State.datasetLoading) {
    refreshFilteredPlot();
    renderSearchResults({ reveal: false });
  }
  renderReferences();
}

function renderTagOptions() {
  const list = $('filter-tag-options');
  list.replaceChildren();
  const query = $('filter-tag-search').value.trim().toLocaleLowerCase();
  const options = [...(State.filterIndexes.tags || [])].filter(([, tag]) => tag.name.toLocaleLowerCase().includes(query));
  $('filter-tags-summary').textContent = options.length > 60 ? `${options.length} tags — type to narrow the first 60 shown.` : `${options.length} tags`;
  for (const [id, tag] of options.slice(0, 60)) {
    const row = document.createElement('div');
    row.className = 'filter-tag-row';
    const name = document.createElement('span');
    name.textContent = tag.name;
    row.append(name);
    for (const [key, other, label] of [['tags', 'excludedTags', 'Include'], ['excludedTags', 'tags', 'Exclude']]) {
      const button = document.createElement('button');
      button.textContent = label;
      button.setAttribute('aria-label', `${label} tag ${tag.name}`);
      button.setAttribute('aria-pressed', String(State.filters[key].includes(id)));
      button.addEventListener('click', () => {
        const selected = State.filters[key].includes(id);
        State.filters[key] = selected ? State.filters[key].filter(value => value !== id) : [...State.filters[key], id];
        State.filters[other] = State.filters[other].filter(value => value !== id);
        renderTagOptions(); refreshFilters();
      });
      row.append(button);
    }
    list.append(row);
  }
}

async function openCategory(kind) {
  if (State.filterIndexes[kind] || loading.has(kind)) return;
  loading.add(kind);
  const status = $(`filter-${kind}-status`);
  const retry = $(`filter-${kind}-retry`);
  status.textContent = 'Loading…';
  retry.hidden = true;
  try {
    State.filterIndexes[kind] = await load(kind);
    $(`filter-${kind}-fields`).disabled = false;
    status.textContent = '';
    if (kind === 'tags') renderTagOptions();
  } catch (error) {
    status.textContent = `${error.message} Existing filters are unchanged.`;
    retry.hidden = false;
  } finally {
    loading.delete(kind);
  }
}

export function initFilters() {
  const panel = $('filters-panel');
  function setOpen(open) {
    panel.hidden = !open;
    $('filters-btn').setAttribute('aria-expanded', String(open));
    if (open) {
      $('references-panel').hidden = true;
      $('references-btn').setAttribute('aria-expanded', 'false');
    }
  }
  $('filters-btn').addEventListener('click', () => setOpen(panel.hidden));
  $('search-box').addEventListener('focus', () => setOpen(false));
  $('close-filters-btn').addEventListener('click', () => { setOpen(false); $('filters-btn').focus(); });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !panel.hidden) { setOpen(false); $('filters-btn').focus(); }
  });
  // Opening the panel downloads nothing. Each category fetches on first expansion.
  for (const kind of ['years', 'platforms', 'tags']) {
    $(`filter-${kind}`).addEventListener('toggle', event => { if (event.target.open) openCategory(kind); });
    $(`filter-${kind}-retry`).addEventListener('click', () => openCategory(kind));
  }
  let yearTimer;
  $('filter-years-fields').addEventListener('input', () => {
    clearTimeout(yearTimer);
    yearTimer = setTimeout(() => {
      const from = $('filter-from'); const to = $('filter-to');
      from.setCustomValidity(''); to.setCustomValidity('');
      if (from.value && to.value && Number(from.value) > Number(to.value)) to.setCustomValidity('End year must be at least the start year.');
      const valid = from.checkValidity() && to.checkValidity();
      $('filter-year-error').textContent = valid ? '' : 'Enter whole years from 1900–2199, with the end year at least the start year.';
      if (!valid) return;
      Object.assign(State.filters, { from: from.value === '' ? null : Number(from.value),
        to: to.value === '' ? null : Number(to.value), unknownYears: $('filter-unknown-years').checked,
        upcoming: $('filter-upcoming').checked });
      refreshFilters();
    }, 250);
  });
  $('filter-platforms-fields').addEventListener('change', () => {
    State.filters.platforms = [...document.querySelectorAll('[name="filter-platform"]:checked')].map(input => Number(input.value));
    State.filters.platformMode = $('filter-platform-mode').value;
    refreshFilters();
  });
  $('filter-tag-search').addEventListener('input', renderTagOptions);
  $('filter-tag-mode').addEventListener('change', () => { State.filters.tagMode = $('filter-tag-mode').value; refreshFilters(); });
  $('filters-keep-pins').addEventListener('change', () => { State.filters.keepPins = $('filters-keep-pins').checked; refreshFilters(); });
  $('reset-filters-btn').addEventListener('click', () => {
    clearTimeout(yearTimer);
    $('filter-year-error').textContent = '';
    State.filters = defaultFilters();
    $('filters-form').reset();
    for (const id of ['filter-from', 'filter-to']) $(id).setCustomValidity('');
    if (State.filterIndexes.tags) renderTagOptions();
    refreshFilters();
  });
  refreshFilters({ renderPlot: false });
}
