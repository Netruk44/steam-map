import { State } from './state.js';
import { reviewToColor } from './utils.js';
import { defaultFilters, activeFilterCount, createFilterLoader, matchesFilters, reviewRatings } from './filters-core.js';
import { refreshFilteredPlot } from './plot.js';
import { renderReferences } from './references.js';
import { renderSearchResults } from './search-results.js';

const $ = id => document.getElementById(id);
let load = createFilterLoader();
let loading = new Set();

export function switchFilterSnapshot(root) {
  clearTimeout(yearTimer); clearTimeout(reviewCountTimer);
  load = createFilterLoader(fetch, root);
  loading = new Set();
  State.filterIndexes = {};
  State.filters = defaultFilters();
  $('filters-form').reset();
  $('filter-review-count-error').textContent = '';
  $('filter-year-error').textContent = '';
  for (const id of ['filter-from', 'filter-to', 'filter-review-min', 'filter-review-max']) $(id).setCustomValidity('');
  for (const kind of ['years', 'platforms', 'tags']) {
    $(`filter-${kind}`).open = false;
    $(`filter-${kind}-fields`).disabled = true;
    $(`filter-${kind}-retry`).hidden = true;
    $(`filter-${kind}-status`).textContent = '';
  }
  renderTagOptions();
  renderReviewOptions();
}

export function refreshFilters({ renderPlot = true } = {}) {
  const active = activeFilterCount(State.filters);
  State.visibleIndices = active ? State.appids.flatMap((appid, i) => matchesFilters(appid, State.filters, State.filterIndexes, State.sharedByAppId?.get(String(appid))) ? [i] : []) : null;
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
  const reviewsReady = State.sharedByAppId != null;
  $('filter-reviews-fields').disabled = $('filter-review-count-fields').disabled = !reviewsReady;
  $('filter-reviews-status').textContent = reviewsReady ? '' : 'Review metadata will be available when a dataset has loaded.';
  const addChip = (text, remove) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button button-compact';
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
  for (const [key, label] of [['reviewRatings', 'Rating'], ['excludedReviewRatings', 'Exclude rating']]) {
    for (const id of f[key]) addChip(`${label}: ${reviewRatings.find(([value]) => value === id)[1]}`, () => {
      f[key] = f[key].filter(value => value !== id);
      renderReviewOptions(); refreshFilters();
    });
  }
  if (f.minReviews != null || f.maxReviews != null) addChip(`Reviews ${f.minReviews ?? 'Any'}–${f.maxReviews ?? 'Any'}`, () => {
    clearTimeout(reviewCountTimer);
    f.minReviews = f.maxReviews = null;
    $('filter-review-min').value = $('filter-review-max').value = '';
    $('filter-review-min').setCustomValidity(''); $('filter-review-max').setCustomValidity('');
    $('filter-review-count-error').textContent = '';
    refreshFilters();
  });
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
      button.type = 'button';
      button.className = 'button button-compact';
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

let reviewCountTimer, yearTimer;

function renderReviewOptions() {
  const list = $('filter-review-options');
  list.replaceChildren();
  for (const [id, label] of reviewRatings) {
    const row = document.createElement('div');
    row.className = 'filter-tag-row';
    const swatch = document.createElement('span');
    swatch.className = 'review-color-swatch';
    swatch.setAttribute('aria-hidden', 'true');
    swatch.style.backgroundColor = reviewToColor(id === 'unknown' ? -1 : Number(id));
    const name = document.createElement('span');
    name.textContent = label;
    row.append(swatch, name);
    for (const [key, other, action] of [
      ['reviewRatings', 'excludedReviewRatings', 'Include'],
      ['excludedReviewRatings', 'reviewRatings', 'Exclude']
    ]) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'button button-compact';
      button.textContent = action;
      button.setAttribute('aria-label', `${action} rating ${label}`);
      button.setAttribute('aria-pressed', String(State.filters[key].includes(id)));
      button.addEventListener('click', () => {
        State.filters[key] = State.filters[key].includes(id) ? State.filters[key].filter(value => value !== id) : [...State.filters[key], id];
        State.filters[other] = State.filters[other].filter(value => value !== id);
        // Keep keyboard focus on the existing control when toggling.
        for (const control of row.querySelectorAll('button')) {
          const selected = control === button ? State.filters[key].includes(id) : State.filters[other].includes(id);
          control.setAttribute('aria-pressed', String(selected));
        }
        refreshFilters();
      });
      row.append(button);
    }
    list.append(row);
  }
}

async function openCategory(kind) {
  if (State.filterIndexes[kind] || loading.has(kind)) return;
  const pending = loading;
  pending.add(kind);
  const status = $(`filter-${kind}-status`);
  const retry = $(`filter-${kind}-retry`);
  status.textContent = 'Loading…';
  retry.hidden = true;
  try {
    const index = await load(kind);
    if (pending !== loading) return;
    State.filterIndexes[kind] = index;
    $(`filter-${kind}-fields`).disabled = false;
    status.textContent = '';
    if (kind === 'tags') renderTagOptions();
  } catch (error) {
    if (pending !== loading) return;
    status.textContent = `${error.message} Existing filters are unchanged.`;
    retry.hidden = false;
  } finally {
    pending.delete(kind);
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
  renderReviewOptions();
  $('filter-review-count-fields').addEventListener('input', () => {
    clearTimeout(reviewCountTimer);
    reviewCountTimer = setTimeout(() => {
      const min = $('filter-review-min'); const max = $('filter-review-max');
      min.setCustomValidity(''); max.setCustomValidity('');
      const value = input => input.value === '' ? null : Number(input.value);
      const minimum = value(min); const maximum = value(max);
      for (const input of [min, max]) {
        if (input.value !== '' && (!Number.isSafeInteger(Number(input.value)) || Number(input.value) < 0)) input.setCustomValidity('Enter a nonnegative whole number.');
      }
      if (minimum != null && maximum != null && minimum > maximum) max.setCustomValidity('Maximum must be at least the minimum.');
      const valid = min.checkValidity() && max.checkValidity();
      $('filter-review-count-error').textContent = valid ? '' : 'Enter nonnegative whole counts, with the maximum at least the minimum. Existing filters are unchanged.';
      if (!valid) return;
      Object.assign(State.filters, { minReviews: minimum, maxReviews: maximum,
        unknownReviewCounts: $('filter-unknown-review-counts').checked });
      refreshFilters();
    }, 250);
  });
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
    clearTimeout(yearTimer); clearTimeout(reviewCountTimer);
    $('filter-review-count-error').textContent = '';
    $('filter-year-error').textContent = '';
    State.filters = defaultFilters();
    $('filters-form').reset();
    for (const id of ['filter-from', 'filter-to', 'filter-review-min', 'filter-review-max']) $(id).setCustomValidity('');
    if (State.filterIndexes.tags) renderTagOptions();
    renderReviewOptions();
    refreshFilters();
  });
  refreshFilters({ renderPlot: false });
}
