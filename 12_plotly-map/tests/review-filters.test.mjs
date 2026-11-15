import assert from 'node:assert/strict';
import { defaultFilters, activeFilterCount, matchesFilters, normalizeReviewSummary } from '../modules/filters-core.js';
import { normalizeSharedMap } from '../modules/network.js';

const shared = normalizeSharedMap({
  10: {review_score:9, total_reviews:1000},
  20: {review_score:8, total_reviews:100},
  30: {review_score:5, total_reviews:10},
  40: {review_score:0, total_reviews:0},
  50: {review_score:-1, total_reviews:-1},
  60: {review_score:null, total_reviews:null},
  70: {review_score:'8', total_reviews:'100'},
  80: {review_score:8, total_reviews:-1}
});
const ids = [...shared.keys()];
let f = defaultFilters();
const matching = (indexes={}) => ids.filter(id => matchesFilters(id, f, indexes, shared.get(id)));
assert.deepEqual(matching(), ids);
assert.equal(activeFilterCount(f), 0);
f.reviewRatings = ['9','8'];
assert.deepEqual(matching(), ['10','20','70','80']);
assert.equal(activeFilterCount(f), 1);
f.excludedReviewRatings = ['8'];
assert.deepEqual(matching(), ['10'], 'exclusions win, even if manually present in both lists');
f.reviewRatings = []; f.excludedReviewRatings = ['5','0'];
assert.deepEqual(matching(), ['10','20','50','60','70','80']);
f.reviewRatings = ['unknown'];
assert.deepEqual(matching(), ['50','60']);
f = {...defaultFilters(), minReviews:100, maxReviews:1000};
assert.deepEqual(matching(), ['10','20','70']);
f.maxReviews = 100;
assert.deepEqual(matching(), ['20','70'], 'boundaries are inclusive');
f.unknownReviewCounts = true;
assert.deepEqual(matching(), ['20','50','60','70','80']);
f.reviewRatings = ['8'];
assert.deepEqual(matching(), ['20','70','80']);
assert.equal(activeFilterCount(f), 2);
f = {...defaultFilters(), maxReviews:0};
assert.deepEqual(matching(), ['40'], 'zero is distinct from unknown');
f = {...defaultFilters(), minReviews:1000};
assert.deepEqual(matching(), ['10']);
f = {...defaultFilters(), maxReviews:100, excludedReviewRatings:['unknown']};
assert.deepEqual(matching(), ['20','30','40','70']);
f = {...defaultFilters(), minReviews:100, reviewRatings:['8'], tags:['s']};
assert.deepEqual(matching({tags:new Map([['s',{apps:new Set(['20'])}]])}), ['20'], 'review groups compose with lazy tags using app IDs');
f = defaultFilters();
assert.equal(activeFilterCount(f), 0);
assert.deepEqual(matching(), ids, 'reset restores the population');
assert.deepEqual(normalizeReviewSummary({total_reviews:0, review_score:null}), {count:0,rating:'0'});
for (const bad of [null, undefined, '', ' ', 'unknown', -1, 1.5, Infinity, true, [], {}, Number.MAX_SAFE_INTEGER+1]) {
  assert.equal(normalizeReviewSummary({total_reviews:bad}).count, null, `unknown count ${String(bad)}`);
}
assert.equal(normalizeReviewSummary({review_score:10}).rating, 'unknown');
assert.equal(normalizeReviewSummary({review_score:'8', total_reviews:'100'}).rating, '8');
assert.equal(normalizeReviewSummary().rating, 'unknown');
console.log('Passed: review rating inclusion/exclusion, inclusive counts, zero/unknown handling, and combined filters');
