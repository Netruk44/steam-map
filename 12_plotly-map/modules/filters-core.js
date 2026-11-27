// Steam summary categories are mutually exclusive; included ratings use OR.
export const reviewRatings = [
  ['9', 'Overwhelmingly Positive'], ['8', 'Very Positive'], ['7', 'Positive'],
  ['6', 'Mostly Positive'], ['5', 'Mixed'], ['4', 'Mostly Negative'],
  ['3', 'Negative'], ['2', 'Very Negative'], ['1', 'Overwhelmingly Negative'],
  ['0', 'Unrated / no reviews'], ['unknown', 'Unknown rating']
];

function nonnegativeInteger(value) {
  if (!['number', 'string'].includes(typeof value) || typeof value === 'string' && !value.trim()) return null;
  const number = Number(value);
  return Number.isSafeInteger(number) && number >= 0 ? number : null;
}

export function normalizeReviewSummary(summary) {
  const count = nonnegativeInteger(summary?.total_reviews);
  const score = nonnegativeInteger(summary?.review_score);
  return { count, rating: count === 0 ? '0' : score != null && score <= 9 ? String(score) : 'unknown' };
}

export function defaultFilters() {
  return { from: null, to: null, unknownYears: false, upcoming: false,
    platforms: [], platformMode: 'any', tags: [], tagMode: 'all', excludedTags: [],
    reviewRatings: [], excludedReviewRatings: [], minReviews: null, maxReviews: null,
    unknownReviewCounts: false, keepPins: true };
}

export function activeFilterCount(filters) {
  return Number(filters.from != null || filters.to != null) + Number(filters.platforms.length > 0)
    + Number(filters.tags.length > 0 || filters.excludedTags.length > 0)
    + Number(filters.reviewRatings.length > 0 || filters.excludedReviewRatings.length > 0)
    + Number(filters.minReviews != null || filters.maxReviews != null);
}

export function decodeFilterIndex(raw, kind) {
  if (raw?.version !== 1 || raw.kind !== kind) throw new Error('Unsupported filter index. Please reload the page.');
  if (kind === 'tags') {
    if (!Array.isArray(raw.tags)) throw new Error('Invalid tag index');
    const tags = new Map();
    for (const entry of raw.tags) {
      if (!Array.isArray(entry) || typeof entry[0] !== 'string' || typeof entry[1] !== 'string' || !Array.isArray(entry[2])) throw new Error('Invalid tag entry');
      tags.set(entry[0], { name: entry[1], apps: new Set(entry[2].map(String)) });
    }
    return tags;
  }
  if (!raw.values || typeof raw.values !== 'object' || Array.isArray(raw.values)) throw new Error('Invalid filter index');
  const values = new Map(Object.entries(raw.values));
  for (const value of values.values()) {
    if (kind === 'years' && (!Array.isArray(value) || value.length !== 2 ||
      !(value[0] === null || Number.isInteger(value[0])) || !['released', 'upcoming', 'unknown'].includes(value[1]))) throw new Error('Invalid release year');
    if (kind === 'platforms' && !(value === null || Number.isInteger(value) && value >= 0 && value <= 7)) throw new Error('Invalid platform flags');
  }
  return values;
}

export function createFilterLoader(fetcher = fetch, dataRoot = "./data") {
  let manifestPromise;
  const requests = new Map();
  async function json(url) {
    const response = await fetcher(url);
    if (!response.ok) throw new Error(`Could not load filters (${response.status}).`);
    return response.json();
  }
  return function load(kind) {
    if (!['years', 'platforms', 'tags'].includes(kind)) return Promise.reject(new Error('Unknown filter category'));
    if (!requests.has(kind)) {
      if (!manifestPromise) manifestPromise = json(`${dataRoot}/filters/manifest.json`).then(manifest => {
        if (manifest.version !== 1 || !manifest.categories) throw new Error('Unsupported filter manifest');
        return manifest;
      }).catch(error => { manifestPromise = null; throw error; });
      requests.set(kind, manifestPromise.then(manifest => {
        const filename = manifest.categories[kind]?.url;
        if (typeof filename !== 'string' || !/^filter-(years|platforms|tags)\.[a-f0-9]+\.json$/.test(filename)) throw new Error('Invalid filter filename');
        return json(`${dataRoot}/filters/${filename}`);
      }).then(raw => decodeFilterIndex(raw, kind)).catch(error => { requests.delete(kind); throw error; }));
    }
    return requests.get(kind);
  };
}

export function matchesFilters(appid, filters, indexes, reviewSummary) {
  const id = String(appid);
  if (filters.from != null || filters.to != null) {
    if (!indexes.years) throw new Error('Year filters have not loaded');
    const [year, status] = indexes.years.get(id) || [null, 'unknown'];
    if (status === 'upcoming' && !filters.upcoming) return false;
    if (year == null) { if (!filters.unknownYears) return false; }
    else if (filters.from != null && year < filters.from || filters.to != null && year > filters.to) return false;
  }
  if (filters.platforms.length) {
    if (!indexes.platforms) throw new Error('Platform filters have not loaded');
    const mask = indexes.platforms.get(id);
    if (mask == null) return false;
    if (filters.platformMode === 'all' ? !filters.platforms.every(bit => mask & bit) : !filters.platforms.some(bit => mask & bit)) return false;
  }
  if (filters.tags.length || filters.excludedTags.length) {
    if (!indexes.tags) throw new Error('Tag filters have not loaded');
    const hasTag = tag => indexes.tags.get(tag)?.apps.has(id) || false;
    if (filters.tags.length && (filters.tagMode === 'all' ? !filters.tags.every(hasTag) : !filters.tags.some(hasTag))) return false;
    if (filters.excludedTags.some(hasTag)) return false;
  }
  if (filters.reviewRatings.length || filters.excludedReviewRatings.length || filters.minReviews != null || filters.maxReviews != null) {
    const { rating, count } = normalizeReviewSummary(reviewSummary);
    if (filters.reviewRatings.length && !filters.reviewRatings.includes(rating)) return false;
    if (filters.excludedReviewRatings.includes(rating)) return false;
    if (filters.minReviews != null || filters.maxReviews != null) {
      if (count == null) { if (!filters.unknownReviewCounts) return false; }
      else if (filters.minReviews != null && count < filters.minReviews || filters.maxReviews != null && count > filters.maxReviews) return false;
    }
  }
  return true;
}
