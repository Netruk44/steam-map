import { config, datasetManifest, datasetStorageKey, layout } from "./modules/config.js";
import { State } from "./modules/state.js";
import { applySearch, buildPlotTraces, initPlot, recomputeBaseStyles, resetStyles, wirePlotClickHandler, zoomPlot } from "./modules/plot.js";
import { initTouchZoom, wirePlotTouchZoom } from "./modules/touch-zoom.js";
import { initUiRenderer, resetSelectionUi, setDatasetError, setDatasetStatus, toggleAbout } from "./modules/ui-renderer.js";
import { initImagePopover } from "./modules/ui-popover.js";
import { fetchJson, debounce } from "./modules/utils.js";
import { hydrateSharedArrays, loadSharedData } from "./modules/network.js";

const plotDiv = document.getElementById("plot");
const searchBox = document.getElementById("search-box");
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

async function loadDataset(datasetId) {
  if (State.datasetLoading) return;
  const manifestEntry = datasetManifest.find((d) => d.id === datasetId) || datasetManifest[0];
  if (!manifestEntry) {
    setDatasetError("No datasets are defined.");
    return;
  }
  State.datasetLoading = true;
  datasetLoadBtn.disabled = true;
  setDatasetStatus("Loading…");
  setDatasetError("");
  try {
    await loadSharedData();
    State.appDataCache = new Map();
    const payload = await fetchJson(manifestEntry.file);
    if (!payload?.xs || !payload?.ys || !payload?.appids) {
      throw new Error("Dataset missing xs/ys/appids");
    }
    if (payload.xs.length !== payload.ys.length || payload.xs.length !== payload.appids.length) {
      throw new Error("Dataset arrays differ in length");
    }
    State.xs = payload.xs;
    State.ys = payload.ys;
    State.appids = payload.appids;
    const shared = hydrateSharedArrays(State.appids);
    State.labels = shared.labelsArr;
    State.totalReviews = shared.totalsArr;
    State.reviewScores = shared.scoresArr;
    State.n = State.labels.length;
    recomputeBaseStyles();
    State.lastQuery = "";
    resetSelectionUi();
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
    setDatasetStatus(`Currently using: ${manifestEntry.label}`);
    localStorage.setItem(datasetStorageKey, State.activeDatasetId);
  } catch (err) {
    console.error(err);
    setDatasetError(err.message || "Failed to load dataset.");
    setDatasetStatus("");
  } finally {
    State.datasetLoading = false;
    datasetLoadBtn.disabled = false;
  }
}

function initDatasetControls() {
  datasetSelectEl.innerHTML = datasetManifest.map((entry) => {
    return `<option value="${entry.id}">${entry.label}</option>`;
  }).join("");
  datasetSelectEl.addEventListener("change", () => {
    const selected = datasetManifest.find((d) => d.id === datasetSelectEl.value);
    datasetNotesEl.textContent = selected?.notes || "";
    setDatasetError("");
  });
  datasetLoadBtn.addEventListener("click", () => loadDataset(datasetSelectEl.value));
  const saved = localStorage.getItem(datasetStorageKey);
  const initial = datasetManifest.find((d) => d.id === saved) ? saved : datasetManifest[0]?.id;
  if (initial) {
    datasetSelectEl.value = initial;
    const selected = datasetManifest.find((d) => d.id === initial);
    datasetNotesEl.textContent = selected?.notes || "";
    loadDataset(initial);
  } else {
    datasetNotesEl.textContent = "No datasets available.";
    setDatasetError("Please add a dataset entry.");
  }
}

const debouncedSearch = debounce(() => applySearch(searchBox.value), 250);

searchBox.addEventListener("input", debouncedSearch);

clearBtn.addEventListener("click", () => {
  searchBox.value = "";
  State.lastQuery = "";
  resetStyles();
  resetSelectionUi();
});

openLinkBtn.addEventListener("click", () => {
  if (!State.pendingSelection) return;
  window.open(State.pendingSelection.url, "_blank", "noopener");
});

zoomInBtn.addEventListener("click", () => zoomPlot(0.7));
zoomOutBtn.addEventListener("click", () => zoomPlot(1.3));

aboutBtn.addEventListener("click", () => toggleAbout(true));
closeAboutBtn.addEventListener("click", () => toggleAbout(false));
aboutOverlay.addEventListener("click", (e) => {
  if (e.target === aboutOverlay || e.target.classList.contains("about-backdrop")) {
    toggleAbout(false);
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && State.aboutOpen) toggleAbout(false);
});

initDatasetControls();
