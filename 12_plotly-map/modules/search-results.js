import { State } from "./state.js";
import { applySearch, resetStyles, selectPointByIndex } from "./plot.js";
import { resetSelectionUi } from "./ui-renderer.js";
import { clamp, debounce } from "./utils.js";

let searchBox = null;
let searchWrap = null;
let searchDropdown = null;
let searchCountEl = null;
let searchResultsEl = null;
let searchMoreEl = null;
let searchPrevBtn = null;
let searchNextBtn = null;
let clearBtn = null;

function setSearchDropdownVisible(visible) {
  searchDropdown.hidden = !visible;
  searchBox.setAttribute("aria-expanded", visible ? "true" : "false");
}

export function renderSearchResults({ reveal = true } = {}) {
  if (!searchBox) return;
  const query = State.lastQuery || "";
  const results = Array.isArray(State.searchResults) ? State.searchResults : [];
  if (!query || query.length < 2) {
    searchResultsEl.innerHTML = "";
    searchCountEl.textContent = "";
    searchMoreEl.hidden = true;
    searchPrevBtn.disabled = true;
    searchNextBtn.disabled = true;
    setSearchDropdownVisible(false);
    return;
  }
  const total = results.length;
  const activeIndex = State.searchIndex;
  searchCountEl.textContent = `${total} match${total === 1 ? "" : "es"}${State.hiddenSearchCount ? ` · ${State.hiddenSearchCount} hidden by filters` : ""}`;
  searchResultsEl.innerHTML = "";
  results.forEach((idx, i) => {
    const absoluteIndex = i;
    const label = State.labels[idx];
    const row = document.createElement("button");
    row.type = "button";
    row.className = `button button-row search-result${absoluteIndex === activeIndex ? " active" : ""}`;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", absoluteIndex === activeIndex ? "true" : "false");
    row.dataset.searchIndex = String(absoluteIndex);
    const title = document.createElement("span");
    title.className = "search-result-title";
    title.textContent = label;
    row.appendChild(title);
    searchResultsEl.appendChild(row);
  });
  searchMoreEl.hidden = true;
  searchPrevBtn.disabled = activeIndex <= 0;
  searchNextBtn.disabled = total === 0 || activeIndex >= total - 1;
  if (reveal) setSearchDropdownVisible(true);
}

function setSearchIndex(nextIndex, { select = false, recenter = false } = {}) {
  const results = Array.isArray(State.searchResults) ? State.searchResults : [];
  if (!results.length) return;
  const clampedIndex = clamp(nextIndex, 0, results.length - 1);
  State.searchIndex = clampedIndex;
  renderSearchResults();
  if (select) {
    const target = results[clampedIndex];
    selectPointByIndex(target, { recenter });
    setSearchDropdownVisible(false);
  } else {
    searchResultsEl.querySelector(".active")?.scrollIntoView({ block: "nearest" });
  }
}

export function initSearchResults(elements) {
  searchBox = elements.searchBox;
  searchWrap = elements.searchWrap;
  searchDropdown = elements.searchDropdown;
  searchCountEl = elements.searchCountEl;
  searchResultsEl = elements.searchResultsEl;
  searchMoreEl = elements.searchMoreEl;
  searchPrevBtn = elements.searchPrevBtn;
  searchNextBtn = elements.searchNextBtn;
  clearBtn = elements.clearBtn;

  const debouncedSearch = debounce(() => {
    applySearch(searchBox.value);
    renderSearchResults();
  }, 250);

  searchBox.addEventListener("input", debouncedSearch);
  searchBox.addEventListener("focus", () => {
    const hasResults = Array.isArray(State.searchResults) && State.searchResults.length > 0;
    if (hasResults || State.lastQuery.length >= 2) renderSearchResults();
  });
  searchBox.addEventListener("click", () => {
    if (searchDropdown.hidden && State.lastQuery.length >= 2) renderSearchResults();
  });
  searchBox.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      const hasResults = Array.isArray(State.searchResults) && State.searchResults.length > 0;
      if (!hasResults) return;
      e.preventDefault();
      const next = State.searchIndex < 0 ? 0 : State.searchIndex + 1;
      setSearchIndex(next);
    }
    if (e.key === "ArrowUp") {
      const hasResults = Array.isArray(State.searchResults) && State.searchResults.length > 0;
      if (!hasResults) return;
      e.preventDefault();
      const next = State.searchIndex <= 0 ? 0 : State.searchIndex - 1;
      setSearchIndex(next);
    }
    if (e.key === "Enter") {
      if (State.searchIndex >= 0) {
        e.preventDefault();
        setSearchIndex(State.searchIndex, { select: true, recenter: true });
      }
    }
    if (e.key === "Escape" && !searchDropdown.hidden) {
      setSearchDropdownVisible(false);
    }
  });
  searchBox.addEventListener("blur", () => {
    setTimeout(() => {
      if (!searchWrap.contains(document.activeElement)) {
        setSearchDropdownVisible(false);
      }
    }, 120);
  });

  clearBtn.addEventListener("click", () => {
    searchBox.value = "";
    State.lastQuery = "";
    State.searchResults = [];
    State.searchIndex = -1;
    resetStyles();
    resetSelectionUi();
    renderSearchResults();
  });

  searchResultsEl.addEventListener("click", (e) => {
    const button = e.target.closest("[data-search-index]");
    if (!button) return;
    const index = Number(button.dataset.searchIndex);
    setSearchIndex(index, { select: true, recenter: true });
  });
  searchPrevBtn.addEventListener("click", () => {
    setSearchIndex(State.searchIndex - 1, { select: true, recenter: true });
  });
  searchNextBtn.addEventListener("click", () => {
    setSearchIndex(State.searchIndex + 1, { select: true, recenter: true });
  });
  document.addEventListener("click", (e) => {
    if (!searchWrap.contains(e.target)) {
      setSearchDropdownVisible(false);
    }
  });

  searchWrap.addEventListener("focusout", () => {
    setTimeout(() => {
      if (!searchWrap.contains(document.activeElement)) {
        setSearchDropdownVisible(false);
      }
    }, 120);
  });
  searchDropdown.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      searchBox.focus();
      setSearchDropdownVisible(false);
    }
  });
}
