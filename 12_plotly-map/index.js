import * as viewerConfig from "./modules/config.js";
const { config, datasetStorageKey, layout } = viewerConfig;
let datasetManifest = viewerConfig.datasetManifest;
let defaultDataset;
let datasetSections = [];
import { State } from "./modules/state.js";
import { buildPlotTraces, initPlot, recomputeBaseStyles, wirePlotClickHandler, zoomPlot } from "./modules/plot.js";
import { initTouchZoom, wirePlotTouchZoom } from "./modules/touch-zoom.js";
import { initUiRenderer, resetSelectionUi, setDatasetError, setDatasetStatus, toggleAbout } from "./modules/ui-renderer.js";
import { initImagePopover } from "./modules/ui-popover.js";
import { fetchJson, normalizeSearchText } from "./modules/utils.js";
import { hydrateSharedArrays, loadSharedData } from "./modules/network.js";
import { initSearchResults } from "./modules/search-results.js";

import { initFilters, refreshFilters, switchFilterSnapshot } from "./modules/filters.js";
import { initReferences, renderReferences } from "./modules/references.js";

const plotDiv = document.getElementById("plot");
const searchBox = document.getElementById("search-box");
const searchWrap = document.querySelector(".search-wrap");
const searchDropdown = document.getElementById("search-dropdown");
const searchCountEl = document.getElementById("search-count");
const searchResultsEl = document.getElementById("search-results");
const searchMoreEl = document.getElementById("search-more");
const searchPrevBtn = document.getElementById("search-prev-btn");
const searchNextBtn = document.getElementById("search-next-btn");
const clearBtn = document.getElementById("clear-btn");
const zoomInBtn = document.getElementById("zoom-in-btn");
const zoomOutBtn = document.getElementById("zoom-out-btn");
const banner = document.getElementById("selection-banner");
const bannerTitle = document.getElementById("selection-title");
const bannerDetail = document.getElementById("selection-detail");
const bannerTags = document.getElementById("selection-tags");
const bannerPlatforms = document.getElementById("selection-platforms");
const bannerImages = document.getElementById("selection-images");
const openLinkBtn = document.getElementById("open-link-btn");
const bannerMeta = document.getElementById("selection-meta");
const aboutBtn = document.getElementById("about-btn");
const aboutOverlay = document.getElementById("about-overlay");
const closeAboutBtn = document.getElementById("close-about-btn");
const aboutTabs = Array.from(aboutOverlay.querySelectorAll('[role="tab"]'));
const datasetSelectEl = document.getElementById("dataset-select");
const datasetNotesEl = document.getElementById("dataset-notes");
const datasetLoadBtn = document.getElementById("dataset-load-btn");
const datasetStatusEl = document.getElementById("dataset-status");
const datasetErrorEl = document.getElementById("dataset-error");

initUiRenderer({
  banner,
  bannerTitle,
  bannerDetail,
  bannerTags,
  bannerPlatforms,
  bannerImages,
  openLinkBtn,
  bannerMeta,
  aboutOverlay,
  datasetStatusEl,
  datasetErrorEl,
  plotDiv
});

initImagePopover({ bannerEl: banner });
initPlot({ plotDiv });
initTouchZoom({ plotDiv });
initReferences();
initFilters();

async function loadDataset(datasetId) {
  if (State.datasetLoading) return;
  const manifestEntry = datasetManifest.find((d) => d.id === datasetId) || datasetManifest[0];
  if (!manifestEntry) {
    setDatasetError("No datasets are defined.");
    return;
  }
  State.datasetLoading = true;
  datasetLoadBtn.disabled = true;
  renderReferences();
  setDatasetStatus("Loading…");
  setDatasetError("");
  try {
    const dataRoot = manifestEntry.dataRoot || "./data";
    const [sharedData, payload] = await Promise.all([
      loadSharedData(dataRoot), fetchJson(manifestEntry.file)
    ]);
    if (!payload?.xs || !payload?.ys || !payload?.appids) {
      throw new Error("Dataset missing xs/ys/appids");
    }
    if (payload.xs.length !== payload.ys.length || payload.xs.length !== payload.appids.length) {
      throw new Error("Dataset arrays differ in length");
    }
    resetSelectionUi();
    if (dataRoot !== State.dataRoot) {
      State.dataRoot = dataRoot;
      State.appDataCache = new Map();
      switchFilterSnapshot(dataRoot);
    }
    State.sharedByAppId = sharedData;
    State.xs = payload.xs;
    State.ys = payload.ys;
    State.appids = payload.appids;
    const shared = hydrateSharedArrays(State.appids);
    State.labels = shared.labelsArr;
    State.labelsLower = State.labels.map((label) => normalizeSearchText(label));
    State.totalReviews = shared.totalsArr;
    State.reviewScores = shared.scoresArr;
    State.n = State.labels.length;
    recomputeBaseStyles();
    refreshFilters({ renderPlot: false });
    searchBox.value = "";
    searchDropdown.hidden = true;
    searchBox.setAttribute("aria-expanded", "false");
    State.lastQuery = "";
    State.searchResults = [];
    State.searchIndex = -1;
    const traces = buildPlotTraces();
    if (!State.plotInitialized) {
      await Plotly.newPlot(plotDiv, traces, layout, config);
      State.plotInitialized = true;
      wirePlotClickHandler();
      if (!State.touchZoomWired) {
        wirePlotTouchZoom();
        State.touchZoomWired = true;
      }
    } else {
      await Plotly.react(plotDiv, traces, layout, config);
    }
    State.activeDatasetId = manifestEntry.id;
    renderReferences();
    const sectionLabel = datasetSections.find((section) => section.id === manifestEntry.section)?.label;
    const activeLabel = sectionLabel ? `${sectionLabel} | ${manifestEntry.label}` : manifestEntry.label;
    setDatasetStatus(`Currently using: ${activeLabel}`);
    localStorage.setItem(datasetStorageKey, State.activeDatasetId);
  } catch (err) {
    console.error(err);
    setDatasetError(err.message || "Failed to load dataset.");
    setDatasetStatus("");
  } finally {
    State.datasetLoading = false;
    refreshFilters();
    datasetLoadBtn.disabled = false;
    renderReferences();
  }
}

function initDatasetControls() {
  const saved = localStorage.getItem(datasetStorageKey);
  const initial = datasetManifest.some(entry => entry.id === saved) ? saved : (defaultDataset || datasetManifest[0]?.id);
  const sections = datasetSections.filter(section => datasetManifest.some(entry => entry.section === section.id));
  if (sections.length && datasetManifest.some(entry => !entry.section)) {
    sections.push({ id: "", label: "Other datasets" });
  }
  function updateNotes() {
    const selected = datasetManifest.find(entry => entry.id === datasetSelectEl.value);
    datasetNotesEl.textContent = selected?.description || selected?.notes || "";
    setDatasetError("");
  }
  function showOptions(entries, selectedId) {
    datasetSelectEl.replaceChildren(...entries.map(entry => new Option(entry.label, entry.id)));
    if (entries.some(entry => entry.id === selectedId)) datasetSelectEl.value = selectedId;
    updateNotes();
  }
  const sectionField = document.getElementById("dataset-section-field");
  const select = document.getElementById("dataset-section-select");
  if (sectionField && select && sections.length > 1) {
    select.replaceChildren(...sections.map(section => new Option(section.label, section.id)));
    select.value = datasetManifest.find(entry => entry.id === initial)?.section || "";
    sectionField.hidden = false;
    const showSection = selectedId => showOptions(datasetManifest.filter(
      entry => (entry.section || "") === select.value), selectedId);
    select.addEventListener("change", () => showSection(State.activeDatasetId));
    showSection(initial);
  } else {
    showOptions(datasetManifest, initial);
  }
  datasetSelectEl.addEventListener("change", updateNotes);
  datasetLoadBtn.addEventListener("click", () => loadDataset(datasetSelectEl.value));
  if (initial) {
    datasetSelectEl.value = initial;
    const selected = datasetManifest.find((d) => d.id === initial);
    datasetNotesEl.textContent = selected?.description || selected?.notes || "";
    loadDataset(initial);
  } else {
    datasetNotesEl.textContent = "No datasets available.";
    setDatasetError("Please add a dataset entry.");
  }
}

openLinkBtn.addEventListener("click", () => {
  if (!State.pendingSelection) return;
  window.open(State.pendingSelection.url, "_blank", "noopener");
});

zoomInBtn.addEventListener("click", () => zoomPlot(0.7));
zoomOutBtn.addEventListener("click", () => zoomPlot(1.3));

function closeAbout() {
  toggleAbout(false);
  aboutBtn.focus();
}

aboutBtn.addEventListener("click", () => {
  toggleAbout(true);
  closeAboutBtn.focus();
});
closeAboutBtn.addEventListener("click", closeAbout);
function selectAboutTab(selectedTab) {
  aboutTabs.forEach((tab) => {
    const selected = tab === selectedTab;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !selected;
  });
}

aboutTabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectAboutTab(tab));
  tab.addEventListener("keydown", (event) => {
    let nextIndex;
    switch (event.key) {
      case "ArrowRight": nextIndex = (index + 1) % aboutTabs.length; break;
      case "ArrowLeft": nextIndex = (index - 1 + aboutTabs.length) % aboutTabs.length; break;
      case "Home": nextIndex = 0; break;
      case "End": nextIndex = aboutTabs.length - 1; break;
      default: return;
    }
    event.preventDefault();
    selectAboutTab(aboutTabs[nextIndex]);
    aboutTabs[nextIndex].focus();
  });
});

aboutOverlay.addEventListener("click", (e) => {
  if (e.target === aboutOverlay || e.target.classList.contains("about-backdrop")) {
    closeAbout();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && State.aboutOpen) closeAbout();
});

async function loadDatasetControls() {
  try {
    if (viewerConfig.datasetManifestUrl) {
      const manifest = await fetchJson(viewerConfig.datasetManifestUrl);
      if (manifest.version !== 1 || !Array.isArray(manifest.datasets)) throw new Error("Invalid dataset manifest");
      datasetManifest = manifest.datasets;
      defaultDataset = manifest.default;
      datasetSections = manifest.sections || [];
    }
    initDatasetControls();
  } catch (error) {
    setDatasetError(error.message);
  }
}
loadDatasetControls();
initSearchResults({
  searchBox,
  searchWrap,
  searchDropdown,
  searchCountEl,
  searchResultsEl,
  searchMoreEl,
  searchPrevBtn,
  searchNextBtn,
  clearBtn
});
