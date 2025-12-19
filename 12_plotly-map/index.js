const defaultColor    = "rgba(90, 150, 250, 0.6)";
const notEnoughDataColor = "rgba(255, 255, 255, 0.15)";
const highlightColor  = "#e74c3c"; // search highlight red
const smallSize       = 3;
const smallSizeScale  = 0.5;
const defaultSize     = 8;
const highlightSize   = 11;
const highlightSizeScale = 1.375;

const datasetManifest = [
  //{ id: "06b-tags", label: "0.6B model - no user tags", file: "./data/data.json", notes: "The smaller model, was shown the game's tags." },
  { id: "qwen4b-02", label: "Qwen3 4B (attempt 3) [15% complete / in progress]", file: "./data/data_4b_reviewdoc.json", notes: "Model: qwen3-embedding-4b.\n\nWas supplied with game title, description, tags and user reviews. Review embedding created by combining all reviews into a single large document (mainly for a 50% speed boost in processing speed)." },
  { id: "4b-ex-t", label: "Qwen3 4B (attempt 2) [14% complete / stopped]", file: "./data/data_4b_tags.json", notes: "Model: qwen3-embedding-4b.\n\nWas supplied with game title, description, tags and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
  { id: "4b-ex-nt", label: "Qwen3 4B (attempt 1) [20% complete / stopped]", file: "./data/data_4b_exclusive_notags.json", notes: "Model: qwen3-embedding-4b.\n\nWas supplied with game title, description, steam categories (NOT tags!) and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
  //{ id: "4b-notags", label: "4B model (alt) - no user tags", file: "./data/data_4b_notags.json", notes: "Same as regular 4B model except if a game has no reviews or if its reviews aren't processed yet, then its position is based entirely off of its store description (instead of leaving it out from the map). All games are represented, but point positions are strange, not recommended." },
  { id: "06b-tags", label: "Qwen3 0.6B (attempt 2) [10% complete / stopped]", file: "./data/data_06b_tags.json", notes: "Model: qwen3-embedding-0.6b.\n\nWas supplied with game title, description, tags and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
  { id: "06b-notags", label: "Qwen3 0.6B (attempt 1) [60% complete / stopped]", file: "./data/data_06b_notags.json", notes: "Model: qwen3-embedding-0.6b.\n\nWas supplied with game title, description, steam categories (NOT tags!) and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
];
const sharedDataUrl = "./data/shared.json";
const datasetStorageKey = "steam-map-dataset-id";

let sharedByAppId = null;
let sharedLoadPromise = null;

let xs = [];
let ys = [];
let labels = [];
let appids = [];
let totalReviews = [];
let reviewScores = [];
let n = 0;
let baseColors = [];
let baseLineColors = [];
let baseHoverColors = [];
let baseSizes = [];
let currentSizes = [];

let pendingSelection = null; // { appid, label, url }
let selectedIndex = null;    // numeric index for Plotly overlay
let aboutOpen = false;
let appDataCache = new Map();
let selectionRequestId = 0;
let plotInitialized = false;
let datasetLoading = false;
let activeDatasetId = null;
let lastQuery = "";
let touchZoomWired = false;

const plotDiv   = document.getElementById("plot");
const searchBox = document.getElementById("search-box");
const clearBtn  = document.getElementById("clear-btn");
const zoomInBtn = document.getElementById("zoom-in-btn");
const zoomOutBtn= document.getElementById("zoom-out-btn");
const banner    = document.getElementById("selection-banner");
const bannerTitle = document.getElementById("selection-title");
const bannerDetail= document.getElementById("selection-detail");
const bannerTags  = document.getElementById("selection-tags");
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
const imagePopover = document.createElement("div");
imagePopover.id = "image-popover";
imagePopover.setAttribute("hidden", "hidden");
const imagePopoverImg = document.createElement("img");
imagePopover.appendChild(imagePopoverImg);
document.body.appendChild(imagePopover);

const layout = {
  dragmode: "pan",          // 1-finger drag pans
  hovermode: "closest",
  margin: { l: 20, r: 20, t: 20, b: 20 },
  showlegend: false,
  paper_bgcolor: "#0b141a",
  plot_bgcolor: "#0f1a24",
  font: {
    family: "'Space Grotesk','Segoe UI',sans-serif",
    color: "#d9e6f2"
  },
  xaxis: {
    color: "#8aa2b5",
    gridcolor: "rgba(102,192,244,0.08)",
    zerolinecolor: "rgba(102,192,244,0.12)"
  },
  yaxis: {
    color: "#8aa2b5",
    gridcolor: "rgba(102,192,244,0.08)",
    zerolinecolor: "rgba(102,192,244,0.12)"
  },
  hoverlabel: {
    font: { color: "#0b141a", family: "'Space Grotesk','Segoe UI',sans-serif" }
  }
};

const config = {
  scrollZoom: true,         // mouse wheel + pinch zoom
  displaylogo: false,
  modeBarButtonsToRemove: [
    "select2d","lasso2d","zoom2d","pan2d","toImage",
    "zoomIn2d","zoomOut2d","autoScale2d"
  ],
  responsive: true
};

function setDatasetStatus(text) {
  datasetStatusEl.textContent = text || "";
}

function setDatasetError(text) {
  datasetErrorEl.textContent = text || "";
}

const touchZoomState = {
  pointers: new Map(),
  pinchActive: false,
  startDistance: 0,
  startXRange: null,
  startYRange: null,
  startAnchor: null,
  rafId: 0,
  pending: null,
  fixedRangeRestore: null,
  panActive: false,
  panPointerId: null,
  panStart: null,
  panStartXRange: null,
  panStartYRange: null,
  panRafId: 0,
  panPending: null
};

let activeImageAnchor = null;
let popoverHideTimer = null;
const touchPressMap = new WeakMap();

function hideImagePopover() {
  clearTimeout(popoverHideTimer);
  activeImageAnchor = null;
  imagePopover.classList.remove("visible");
  imagePopover.setAttribute("hidden", "hidden");
  imagePopoverImg.src = "";
}

function scheduleHidePopover() {
  clearTimeout(popoverHideTimer);
  popoverHideTimer = setTimeout(() => hideImagePopover(), 100);
}

function positionImagePopover(anchorRect, naturalWidth, naturalHeight) {
  const bannerRect = banner.getBoundingClientRect();
  const padding = 12;
  let width = naturalWidth || 400;
  let height = naturalHeight || 225;
  const maxWidth = Math.max(120, window.innerWidth - padding * 2);
  const maxHeight = Math.max(120, Math.min(window.innerHeight - padding * 2, bannerRect.top - padding));
  const scale = Math.min(1, maxWidth / width, maxHeight / height);
  if (Number.isFinite(scale) && scale > 0 && scale < 1) {
    width = Math.round(width * scale);
    height = Math.round(height * scale);
  }
  let left = anchorRect.left + (anchorRect.width / 2) - (width / 2);
  left = Math.max(padding, Math.min(left, window.innerWidth - width - padding));
  let top = bannerRect.top - height - 10;
  if (!Number.isFinite(top) || top < padding) {
    top = padding;
  }
  imagePopover.style.width = `${width}px`;
  imagePopover.style.height = `${height}px`;
  imagePopover.style.left = `${left}px`;
  imagePopover.style.top = `${top}px`;
}

function showImagePopover(src, anchorEl) {
  if (!src || !anchorEl || banner.hidden) return;
  clearTimeout(popoverHideTimer);
  activeImageAnchor = anchorEl;
  const apply = (w, h) => {
    if (activeImageAnchor !== anchorEl) return;
    const width = Math.max(1, w || 0);
    const height = Math.max(1, h || 0);
    positionImagePopover(anchorEl.getBoundingClientRect(), width, height);
    imagePopoverImg.src = src;
    imagePopover.removeAttribute("hidden");
    requestAnimationFrame(() => imagePopover.classList.add("visible"));
  };
  if (anchorEl.naturalWidth && anchorEl.naturalHeight) {
    apply(anchorEl.naturalWidth, anchorEl.naturalHeight);
  } else {
    const probe = new Image();
    probe.onload = () => apply(
      probe.naturalWidth || anchorEl.width || 400,
      probe.naturalHeight || anchorEl.height || 225
    );
    probe.src = src;
  }
}

function wireImagePreview(imgEl) {
  imgEl.addEventListener("pointerenter", (e) => {
    if (e.pointerType === "mouse") {
      showImagePopover(imgEl.src, imgEl);
    }
  });
  imgEl.addEventListener("pointerleave", (e) => {
    if (e.pointerType === "mouse") {
      scheduleHidePopover();
    }
  });
  imgEl.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse") return;
    touchPressMap.set(imgEl, { x: e.clientX, y: e.clientY });
  });
  imgEl.addEventListener("pointerup", (e) => {
    if (e.pointerType === "mouse") return;
    const start = touchPressMap.get(imgEl);
    touchPressMap.delete(imgEl);
    if (!start) return;
    const travel = Math.hypot(e.clientX - start.x, e.clientY - start.y);
    if (travel > 8) return; // treat as scroll, ignore
    if (activeImageAnchor === imgEl && !imagePopover.hasAttribute("hidden")) {
      hideImagePopover();
    } else {
      showImagePopover(imgEl.src, imgEl);
    }
  });
  imgEl.addEventListener("pointercancel", () => touchPressMap.delete(imgEl));
}

document.addEventListener("pointerdown", (e) => {
  if (imagePopover.hasAttribute("hidden")) return;
  if (activeImageAnchor && activeImageAnchor.contains(e.target)) return;
  hideImagePopover();
});
window.addEventListener("resize", hideImagePopover);
window.addEventListener("scroll", hideImagePopover, true);

function fetchJson(url) {
  return fetch(url).then((resp) => {
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
    return resp.json();
  });
}

function lerpHexColor(a, b, t) {
  t = Math.max(0, Math.min(1, t));
  a = a.replace(/^#/, "");
  b = b.replace(/^#/, "");
  if (a.length === 3) a = a.split("").map((ch) => ch + ch).join("");
  if (b.length === 3) b = b.split("").map((ch) => ch + ch).join("");
  if (a.length !== 6 || b.length !== 6) {
    throw new Error("Colors must be in 3- or 6-digit hex format.");
  }
  const ar = parseInt(a.slice(0, 2), 16);
  const ag = parseInt(a.slice(2, 4), 16);
  const ab = parseInt(a.slice(4, 6), 16);
  const br = parseInt(b.slice(0, 2), 16);
  const bg = parseInt(b.slice(2, 4), 16);
  const bb = parseInt(b.slice(4, 6), 16);
  const r = Math.round(ar + (br - ar) * t);
  const g = Math.round(ag + (bg - ag) * t);
  const bch = Math.round(ab + (bb - ab) * t);
  const toHex = (x) => x.toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(bch)}`;
}

function reviewToColor(review_score) {
  if (review_score == null) return defaultColor; // missing data
  const num = Number(review_score);
  if (!Number.isFinite(num)) return defaultColor;
  if (num <= 0) return notEnoughDataColor;
  const t = num / 10.0;
  if (t < 0.5) {
    const startColor = "#c85e2d";
    const endColor = "#B9A074";
    const adjustedT = Math.min(1.0, Math.max(0.0, (t - 0.25) * 4.0));
    return lerpHexColor(startColor, endColor, adjustedT);
  } else {
    const startColor = "#B9A074";
    const endColor = "#66C0F4";
    const adjustedT = Math.min(1.0, Math.max(0.0, (t - 0.5) * 4.0));
    return lerpHexColor(startColor, endColor, adjustedT);
  }
}

function parseColorToRgba(color) {
  if (!color || typeof color !== "string") return null;
  if (color.startsWith("#")) {
    const hex = color.replace("#", "");
    const value = hex.length === 3 ? hex.split("").map((ch) => ch + ch).join("") : hex;
    if (value.length !== 6) return null;
    const r = parseInt(value.slice(0, 2), 16);
    const g = parseInt(value.slice(2, 4), 16);
    const b = parseInt(value.slice(4, 6), 16);
    return { r, g, b, a: 1 };
  }
  const match = color.match(/rgba?\s*\(([^)]+)\)/i);
  if (match) {
    const parts = match[1].split(",").map((v) => v.trim());
    if (parts.length < 3) return null;
    const r = Number(parts[0]);
    const g = Number(parts[1]);
    const b = Number(parts[2]);
    const a = parts.length >= 4 ? Number(parts[3]) : 1;
    if ([r, g, b].some((v) => Number.isNaN(v))) return null;
    return { r, g, b, a: Number.isNaN(a) ? 1 : a };
  }
  return null;
}

function hoverFill(color) {
  const parsed = parseColorToRgba(color);
  if (!parsed) return "rgba(15, 26, 36, 0.85)";
  const alpha = Math.min(0.9, Math.max(0.6, (parsed.a ?? 1) * 2));
  return `rgba(${parsed.r}, ${parsed.g}, ${parsed.b}, ${alpha})`;
}

function reviewToSize(total_reviews) {
  const requiredCountForDefaultSize = 100;
  const logN = Math.log10(5 + total_reviews) / Math.log10(1 + requiredCountForDefaultSize);
  return defaultSize * logN;
}

function shardPath(appid) {
  const s = String(appid);
  const first = s[0] || "0";
  const firstTwo = s.slice(0, 2) || first;
  return `${first}/${firstTwo}/${appid}.json`;
}

async function fetchAppJson(appid) {
  if (appDataCache.has(appid)) return appDataCache.get(appid);
  const resp = await fetch(`./data/${shardPath(appid)}`);
  if (!resp.ok) {
    throw new Error(`Failed to fetch app data for ${appid} (${resp.status})`);
  }
  const data = await resp.json();
  appDataCache.set(appid, data);
  return data;
}

function normalizeSharedMap(rawShared) {
  const map = new Map();
  const source = Array.isArray(rawShared?.apps)
    ? rawShared.apps
    : Array.isArray(rawShared)
      ? rawShared
      : (rawShared && typeof rawShared === "object")
        ? Object.entries(rawShared).map(([appid, value]) => ({ ...(value || {}), appid }))
        : [];
  source.forEach((entry) => {
    const appid = entry?.appid ?? entry?.appId ?? entry?.id;
    if (appid == null) return;
    map.set(String(appid), {
      label: entry?.label ?? entry?.name ?? entry?.title ?? "",
      total_reviews: entry?.total_reviews ?? entry?.review_count ?? entry?.reviews ?? -1,
      review_score: entry?.review_score ?? entry?.score ?? -1
    });
  });
  return map;
}

async function loadSharedData(force = false) {
  if (sharedByAppId && !force) return sharedByAppId;
  if (sharedLoadPromise && !force) return sharedLoadPromise;
  sharedLoadPromise = fetchJson(sharedDataUrl)
    .then((raw) => {
      sharedByAppId = normalizeSharedMap(raw);
      return sharedByAppId;
    })
    .catch((err) => {
      sharedLoadPromise = null;
      throw err;
    });
  return sharedLoadPromise;
}

function hydrateSharedArrays(appidList) {
  const labelsArr = new Array(appidList.length);
  const totalsArr = new Array(appidList.length);
  const scoresArr = new Array(appidList.length);
  for (let i = 0; i < appidList.length; i++) {
    const appid = appidList[i];
    const shared = sharedByAppId?.get(String(appid)) || {};
    labelsArr[i] = shared.label || `App ${appid}`;
    totalsArr[i] = Number.isFinite(Number(shared.total_reviews)) ? Number(shared.total_reviews) : -1;
    scoresArr[i] = Number.isFinite(Number(shared.review_score)) ? Number(shared.review_score) : -1;
  }
  return { labelsArr, totalsArr, scoresArr };
}

function recomputeBaseStyles() {
  baseColors = Array.from({ length: n }, (_, i) => reviewToColor(reviewScores?.[i]));
  baseLineColors = baseColors.slice();
  baseHoverColors = baseColors.map(hoverFill);
  baseSizes = Array.from({ length: n }, (_, i) => reviewToSize(totalReviews?.[i]));
  currentSizes = baseSizes.slice();
}

function getSelectionSize(idx) {
  const raw = Array.isArray(currentSizes) ? currentSizes[idx] : currentSizes;
  const baseSize = Number.isFinite(Number(raw)) ? Number(raw) : defaultSize;
  return Math.max(baseSize * highlightSizeScale, baseSize + 3);
}

function updateSelectionMarker(idx) {
  if (idx == null) return;
  const outlineSize = getSelectionSize(idx);
  Plotly.restyle(plotDiv, {
    x: [[xs[idx]]],
    y: [[ys[idx]]],
    "marker.size": [[outlineSize + 2.5]]
  }, [1]);
}

function buildPlotTraces() {
  return [
    {
      x: xs,
      y: ys,
      text: labels,
      hoverinfo: "text",
      mode: "markers",
      type: "scattergl",
      marker: {
        size: baseSizes,
        color: baseColors,
        line: {
          color: baseLineColors,
          width: 0.6
        }
      },
      hoverlabel: {
        bgcolor: baseHoverColors,
        bordercolor: baseHoverColors,
        font: { color: "#0b141a", family: "'Space Grotesk','Segoe UI',sans-serif" }
      }
    },
    {
      x: [],
      y: [],
      mode: "markers",
      type: "scattergl",
      hoverinfo: "skip",
      marker: {
        size: 16,
        color: "rgba(255, 215, 0, 0.6)",
        line: {
          color: "rgba(0, 0, 0, 0.9)",
          width: 2
        }
      },
      showlegend: false
    }
  ];
}

function resetSelectionUi() {
  pendingSelection = null;
  selectedIndex = null;
  if (plotInitialized) {
    Plotly.restyle(plotDiv, {
      x: [[]],
      y: [[]],
      "marker.size": [[]]
    }, [1]);
  }
  bannerTitle.textContent = "Select a point";
  bannerDetail.textContent = "";
  bannerPlatforms.innerHTML = "";
  bannerImages.innerHTML = "";
  bannerMeta.innerHTML = "";
  bannerTags.innerHTML = "";
  openLinkBtn.disabled = true;
  banner.hidden = true;
  hideImagePopover();
}

function resetStyles() {
  if (!plotInitialized || !n) return;
  currentSizes = baseSizes.slice();
  Plotly.restyle(plotDiv, {
    "marker.color": [baseColors],
    "marker.size":  [currentSizes],
    "hoverlabel.bgcolor": [baseHoverColors],
    "hoverlabel.bordercolor": [baseHoverColors]
  }, [0]);
  if (selectedIndex != null) {
    updateSelectionMarker(selectedIndex);
  }
}

function applySearch(query) {
  if (!plotInitialized || !n) return;
  const q = query.toLowerCase().trim();
  if (!q || q.length < 2) {
    lastQuery = q;
    resetStyles();
    return;
  }
  if (q === lastQuery) return;
  lastQuery = q;
  const colors = new Array(n);
  const sizes  = new Array(n);
  const hoverColors = new Array(n);
  for (let i = 0; i < n; i++) {
    const text = String(labels[i]).toLowerCase();
    if (text.includes(q)) {
      colors[i] = highlightColor;
      sizes[i]  = highlightSize;
      hoverColors[i] = hoverFill(highlightColor);
    } else {
      colors[i] = baseColors[i];
      sizes[i]  = smallSize;
      hoverColors[i] = baseHoverColors[i];
    }
  }
  currentSizes = sizes;
  Plotly.restyle(plotDiv, {
    "marker.color": [colors],
    "marker.size":  [currentSizes],
    "hoverlabel.bgcolor": [hoverColors],
    "hoverlabel.bordercolor": [hoverColors]
  }, [0]);
  if (selectedIndex != null) {
    updateSelectionMarker(selectedIndex);
  }
}

function debounce(fn, delay) {
  let timeout;
  return (...args) => {
    clearTimeout(timeout);
    timeout = setTimeout(() => fn(...args), delay);
  };
}

async function loadDataset(datasetId) {
  if (datasetLoading) return;
  const manifestEntry = datasetManifest.find((d) => d.id === datasetId) || datasetManifest[0];
  if (!manifestEntry) {
    setDatasetError("No datasets are defined.");
    return;
  }
  datasetLoading = true;
  datasetLoadBtn.disabled = true;
  setDatasetStatus("Loading…");
  setDatasetError("");
  try {
    await loadSharedData();
    appDataCache = new Map();
    const payload = await fetchJson(manifestEntry.file);
    if (!payload?.xs || !payload?.ys || !payload?.appids) {
      throw new Error("Dataset missing xs/ys/appids");
    }
    if (payload.xs.length !== payload.ys.length || payload.xs.length !== payload.appids.length) {
      throw new Error("Dataset arrays differ in length");
    }
    xs = payload.xs;
    ys = payload.ys;
    appids = payload.appids;
    const shared = hydrateSharedArrays(appids);
    labels = shared.labelsArr;
    totalReviews = shared.totalsArr;
    reviewScores = shared.scoresArr;
    n = labels.length;
    recomputeBaseStyles();
    lastQuery = "";
    resetSelectionUi();
    const traces = buildPlotTraces();
    if (!plotInitialized) {
      await Plotly.newPlot(plotDiv, traces, layout, config);
      plotInitialized = true;
      wirePlotClickHandler();
      if (!touchZoomWired) {
        wirePlotTouchZoom();
        touchZoomWired = true;
      }
    } else {
      await Plotly.react(plotDiv, traces, layout, config);
    }
    activeDatasetId = manifestEntry.id;
    setDatasetStatus(`Currently using: ${manifestEntry.label}`);
    localStorage.setItem(datasetStorageKey, activeDatasetId);
  } catch (err) {
    console.error(err);
    setDatasetError(err.message || "Failed to load dataset.");
    setDatasetStatus("");
  } finally {
    datasetLoading = false;
    datasetLoadBtn.disabled = false;
  }
}

function wirePlotClickHandler() {
  plotDiv.on("plotly_click", async (evt) => {
    const pt = evt.points && evt.points[0];
    if (!pt) return;
    const idx = pt.pointIndex;
    const appid = Array.isArray(appids) ? appids[idx] : null;
    if (appid == null) return;
    const url = `https://store.steampowered.com/app/${appid}/`;
    pendingSelection = { appid, label: labels[idx], url };
    bannerTitle.textContent = labels[idx] || "Selected item";
    bannerDetail.textContent = "Loading details…";
    bannerMeta.textContent = "";
    bannerPlatforms.innerHTML = "";
    bannerImages.innerHTML = "";
    bannerTags.innerHTML = "";
    openLinkBtn.disabled = false;
    banner.hidden = false;
    const requestId = ++selectionRequestId;
    try {
      const appJson = await fetchAppJson(appid);
      if (requestId === selectionRequestId) {
        renderSelectionDetails(appid, labels[idx], appJson);
      }
    } catch (err) {
      console.error(err);
      if (requestId === selectionRequestId) {
        bannerDetail.innerHTML = `
          <!--<span class="detail-pill"><strong>Price</strong><span>Unavailable</span></span>-->
          <span class="detail-pill"><strong>Release</strong><span>-</span></span>
          <span class="detail-pill"><strong>Reviews</strong><span>unknown</span></span>
        `;
        bannerMeta.innerHTML = "";
        bannerTags.innerHTML = `
          <div class="tag-row">
            <span class="tag-label">Tags:</span>
            <div class="tag-list"><span class="tag-empty">Tags unavailable</span></div>
          </div>
        `;
        bannerDetail.appendChild(renderPlatforms([]));
        renderImages(appid, labels[idx], []);
      }
    }
    selectedIndex = idx;
    updateSelectionMarker(idx);
  });
}

function renderPlatforms(platformsList) {
  const normalized = Array.isArray(platformsList)
    ? platformsList.map((p) => String(p).toLowerCase())
    : [];
  const platIcons = [
    { key: "windows", src: "https://cdn.akamai.steamstatic.com/store/icons/icon_platform_win.svg", alt: "Windows" },
    { key: "mac",     src: "https://cdn.akamai.steamstatic.com/store/icons/icon_platform_mac.svg", alt: "Mac" },
    { key: "linux",   src: "https://cdn.akamai.steamstatic.com/store/icons/icon_platform_linux.svg", alt: "Linux" }
  ];
  const pill = document.createElement("span");
  pill.className = "detail-pill platform-pill";
  const label = document.createElement("strong");
  label.textContent = "Platforms";
  pill.appendChild(label);

  const iconsWrap = document.createElement("span");
  iconsWrap.className = "platform-icons";
  const added = [];
  platIcons.forEach(({ key, src, alt }) => {
    if (normalized.includes(key)) {
      const img = document.createElement("img");
      img.src = src;
      img.alt = alt;
      img.width = 16;
      img.height = 16;
      iconsWrap.appendChild(img);
      added.push(key);
    }
  });

  if (!added.length) {
    const text = normalized.length ? normalized.join(", ") : "N/A";
    const span = document.createElement("span");
    span.textContent = text;
    iconsWrap.appendChild(span);
  }

  pill.appendChild(iconsWrap);
  return pill;
}

function renderImages(appid, name, screenshots) {
  hideImagePopover();
  bannerImages.innerHTML = "";
  const headerUrl = `https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/${appid}/header.jpg`;
  const imgUrls = [headerUrl];
  if (Array.isArray(screenshots)) {
    screenshots.forEach((s) => {
      if (typeof s === "string" && s.trim()) imgUrls.push(s);
    });
  } else if (typeof screenshots === "string" && screenshots.trim()) {
    imgUrls.push(screenshots);
  }
  imgUrls.forEach((src, i) => {
    const img = document.createElement("img");
    img.src = src;
    img.alt = name ? `${name} image ${i === 0 ? "(header)" : i}` : "Game image";
    bannerImages.appendChild(img);
    wireImagePreview(img);
  });
}

function renderSelectionDetails(appid, label, data) {
  const priceRaw = data?.price;
  const priceText = priceRaw && priceRaw !== "unknown" ? priceRaw : "No data";
  const releaseRaw = data?.release_date;
  const releaseText = (typeof releaseRaw === "string" && releaseRaw.trim() && releaseRaw !== "-")
    ? releaseRaw
    : "Release date unknown";
  const reviewText = data?.review_description && data.review_description !== "unknown"
    ? data.review_description
    : "Reviews unavailable";
  const tagsList = Array.isArray(data?.tags)
    ? data.tags.filter((t) => typeof t === "string" && t.trim())
    : [];
  const catList = Array.isArray(data?.categories)
    ? data.categories.filter((c) => typeof c === "string" && c.trim())
    : [];
  const chosenTags = tagsList.length ? tagsList : catList;
  bannerDetail.innerHTML = "";
  bannerMeta.innerHTML = "";
  bannerTags.innerHTML = "";

  const detailItems = [
    //{ label: "Price", value: priceText },
    { label: "Release", value: releaseText },
    { label: "Reviews", value: reviewText },
  ];
  detailItems.forEach(({ label, value }) => {
    const pill = document.createElement("span");
    pill.className = "detail-pill";
    const strong = document.createElement("strong");
    strong.textContent = label;
    const text = document.createElement("span");
    text.textContent = value;
    pill.appendChild(strong);
    pill.appendChild(text);
    bannerDetail.appendChild(pill);
  });

  const platformsPill = renderPlatforms(data?.platforms);
  bannerDetail.appendChild(platformsPill);

  const tagsRow = document.createElement("div");
  tagsRow.className = "tag-row";
  const tagLabel = document.createElement("span");
  tagLabel.className = "tag-label";
  tagLabel.textContent = "Tags:";
  tagsRow.appendChild(tagLabel);

  const tagListEl = document.createElement("div");
  tagListEl.className = "tag-list";
  if (chosenTags.length) {
    chosenTags.slice(0, 6).forEach((tag) => {
      const pill = document.createElement("span");
      pill.className = "tag-pill";
      pill.textContent = tag;
      tagListEl.appendChild(pill);
    });
  } else {
    const noTags = document.createElement("span");
    noTags.className = "tag-empty";
    noTags.textContent = "Tags unavailable";
    tagListEl.appendChild(noTags);
  }
  tagsRow.appendChild(tagListEl);
  bannerTags.appendChild(tagsRow);

  renderImages(appid, label, data?.screenshots);
}

const debouncedSearch = debounce(() => applySearch(searchBox.value), 250);

searchBox.addEventListener("input", debouncedSearch);

clearBtn.addEventListener("click", () => {
  searchBox.value = "";
  lastQuery = "";
  resetStyles();
  resetSelectionUi();
});

openLinkBtn.addEventListener("click", () => {
  if (!pendingSelection) return;
  window.open(pendingSelection.url, "_blank", "noopener");
});

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function getPlotRanges() {
  const layout = plotDiv._fullLayout || plotDiv.layout;
  const xaxis = layout?.xaxis;
  const yaxis = layout?.yaxis;
  if (!xaxis || !yaxis) return null;
  if (!Array.isArray(xaxis.range) || !Array.isArray(yaxis.range)) return null;
  return { xRange: xaxis.range.slice(), yRange: yaxis.range.slice() };
}

function getPlotMetrics() {
  const rect = plotDiv.getBoundingClientRect();
  const size = plotDiv._fullLayout?._size;
  const left = rect.left + (size?.l ?? 0);
  const top = rect.top + (size?.t ?? 0);
  const width = size?.w ?? rect.width;
  const height = size?.h ?? rect.height;
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null;
  return { left, top, width, height };
}

function getPointFractions(pointX, pointY, metrics) {
  return {
    x: (pointX - metrics.left) / metrics.width,
    y: (pointY - metrics.top) / metrics.height
  };
}

function getTouchPoints() {
  if (touchZoomState.pointers.size !== 2) return null;
  const iter = touchZoomState.pointers.values();
  const first = iter.next().value;
  const second = iter.next().value;
  if (!first || !second) return null;
  return [first, second];
}

function setPlotFixedRange(locked) {
  if (!plotInitialized) return;
  const layout = plotDiv._fullLayout || plotDiv.layout;
  const xFixed = layout?.xaxis?.fixedrange;
  const yFixed = layout?.yaxis?.fixedrange;
  if (locked) {
    if (!touchZoomState.fixedRangeRestore) {
      touchZoomState.fixedRangeRestore = {
        x: Boolean(xFixed),
        y: Boolean(yFixed)
      };
    }
  }
  const restore = touchZoomState.fixedRangeRestore || { x: false, y: false };
  const nextX = locked ? true : restore.x;
  const nextY = locked ? true : restore.y;
  if (Boolean(xFixed) === nextX && Boolean(yFixed) === nextY) return;
  Plotly.relayout(plotDiv, {
    "xaxis.fixedrange": nextX,
    "yaxis.fixedrange": nextY
  });
  if (!locked) {
    touchZoomState.fixedRangeRestore = null;
  }
}

function startPinchZoom() {
  if (touchZoomState.pinchActive) return;
  const points = getTouchPoints();
  if (!points) return;
  const [p1, p2] = points;
  const distance = Math.hypot(p1.x - p2.x, p1.y - p2.y);
  if (!Number.isFinite(distance) || distance <= 0) return;
  const ranges = getPlotRanges();
  const metrics = getPlotMetrics();
  if (!ranges || !metrics) return;
  const midX = (p1.x + p2.x) / 2;
  const midY = (p1.y + p2.y) / 2;
  const { x: midFracX, y: midFracY } = getPointFractions(midX, midY, metrics);
  const xSpan = ranges.xRange[1] - ranges.xRange[0];
  const ySpan = ranges.yRange[1] - ranges.yRange[0];
  if (!Number.isFinite(xSpan) || !Number.isFinite(ySpan) || xSpan === 0 || ySpan === 0) return;
  touchZoomState.pinchActive = true;
  touchZoomState.startDistance = distance;
  touchZoomState.startXRange = ranges.xRange;
  touchZoomState.startYRange = ranges.yRange;
  touchZoomState.startAnchor = {
    x: ranges.xRange[0] + midFracX * xSpan,
    y: ranges.yRange[1] - midFracY * ySpan
  };
  touchZoomState.pending = { midX, midY, distance };
  setPlotFixedRange(true);
}

function applyPinchZoom() {
  touchZoomState.rafId = 0;
  if (!touchZoomState.pinchActive || !touchZoomState.pending) return;
  const { distance, midX, midY } = touchZoomState.pending;
  const startDistance = touchZoomState.startDistance;
  if (!Number.isFinite(startDistance) || startDistance <= 0) return;
  const scaleRaw = distance / startDistance;
  if (!Number.isFinite(scaleRaw) || scaleRaw <= 0) return;
  const scale = clamp(scaleRaw, 0.2, 6);
  const xRange = touchZoomState.startXRange;
  const yRange = touchZoomState.startYRange;
  if (!xRange || !yRange) return;
  const xSpan = xRange[1] - xRange[0];
  const ySpan = yRange[1] - yRange[0];
  if (!Number.isFinite(xSpan) || !Number.isFinite(ySpan) || xSpan === 0 || ySpan === 0) return;
  const metrics = getPlotMetrics();
  if (!metrics) return;
  const { x: midFracX, y: midFracY } = getPointFractions(midX, midY, metrics);
  const newXSpan = xSpan / scale;
  const newYSpan = ySpan / scale;
  const anchor = touchZoomState.startAnchor || {
    x: (xRange[0] + xRange[1]) / 2,
    y: (yRange[0] + yRange[1]) / 2
  };
  const newX0 = anchor.x - midFracX * newXSpan;
  const newX1 = newX0 + newXSpan;
  const newY1 = anchor.y + midFracY * newYSpan;
  const newY0 = newY1 - newYSpan;
  Plotly.relayout(plotDiv, {
    "xaxis.range": [newX0, newX1],
    "yaxis.range": [newY0, newY1]
  });
  touchZoomState.startDistance = distance;
  touchZoomState.startXRange = [newX0, newX1];
  touchZoomState.startYRange = [newY0, newY1];
  touchZoomState.startAnchor = {
    x: newX0 + midFracX * newXSpan,
    y: newY1 - midFracY * newYSpan
  };
}

function schedulePinchZoom() {
  if (touchZoomState.rafId) return;
  touchZoomState.rafId = requestAnimationFrame(applyPinchZoom);
}

function startTouchPan(pointerId, point) {
  const ranges = getPlotRanges();
  const metrics = getPlotMetrics();
  if (!ranges || !metrics) return false;
  touchZoomState.panActive = true;
  touchZoomState.panPointerId = pointerId;
  touchZoomState.panStart = { x: point.x, y: point.y };
  touchZoomState.panStartXRange = ranges.xRange;
  touchZoomState.panStartYRange = ranges.yRange;
  touchZoomState.panPending = { x: point.x, y: point.y };
  setPlotFixedRange(true);
  return true;
}

function applyTouchPan() {
  touchZoomState.panRafId = 0;
  if (!touchZoomState.panActive || !touchZoomState.panPending || !touchZoomState.panStart) return;
  const { x, y } = touchZoomState.panPending;
  const start = touchZoomState.panStart;
  const xRange = touchZoomState.panStartXRange;
  const yRange = touchZoomState.panStartYRange;
  const metrics = getPlotMetrics();
  if (!xRange || !yRange || !metrics) return;
  const xSpan = xRange[1] - xRange[0];
  const ySpan = yRange[1] - yRange[0];
  if (!Number.isFinite(xSpan) || !Number.isFinite(ySpan) || xSpan === 0 || ySpan === 0) return;
  const dx = x - start.x;
  const dy = y - start.y;
  const dxData = (dx / metrics.width) * xSpan;
  const dyData = (dy / metrics.height) * ySpan;
  const newX0 = xRange[0] - dxData;
  const newX1 = xRange[1] - dxData;
  const newY0 = yRange[0] + dyData;
  const newY1 = yRange[1] + dyData;
  Plotly.relayout(plotDiv, {
    "xaxis.range": [newX0, newX1],
    "yaxis.range": [newY0, newY1]
  });
  touchZoomState.panStart = { x, y };
  touchZoomState.panStartXRange = [newX0, newX1];
  touchZoomState.panStartYRange = [newY0, newY1];
}

function scheduleTouchPan() {
  if (touchZoomState.panRafId) return;
  touchZoomState.panRafId = requestAnimationFrame(applyTouchPan);
}

function endTouchPan({ unlock = true } = {}) {
  touchZoomState.panActive = false;
  touchZoomState.panPointerId = null;
  touchZoomState.panStart = null;
  touchZoomState.panStartXRange = null;
  touchZoomState.panStartYRange = null;
  touchZoomState.panPending = null;
  if (touchZoomState.panRafId) {
    cancelAnimationFrame(touchZoomState.panRafId);
    touchZoomState.panRafId = 0;
  }
  if (unlock) {
    setPlotFixedRange(false);
  }
}

function endPinchZoom({ unlock = true } = {}) {
  touchZoomState.pinchActive = false;
  touchZoomState.startDistance = 0;
  touchZoomState.startXRange = null;
  touchZoomState.startYRange = null;
  touchZoomState.startAnchor = null;
  touchZoomState.pending = null;
  if (touchZoomState.rafId) {
    cancelAnimationFrame(touchZoomState.rafId);
    touchZoomState.rafId = 0;
  }
  if (unlock) {
    setPlotFixedRange(false);
  }
}

function wirePlotTouchZoom() {
  const handlePointerDown = (e) => {
    if (e.pointerType !== "touch") return;
    touchZoomState.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (plotDiv.setPointerCapture) {
      try {
        plotDiv.setPointerCapture(e.pointerId);
      } catch (err) {
        // Ignore if capture isn't supported.
      }
    }
    if (touchZoomState.panActive && touchZoomState.pointers.size >= 2) {
      endTouchPan({ unlock: false });
    }
    if (touchZoomState.pointers.size === 2) {
      startPinchZoom();
      if (touchZoomState.pinchActive) {
        e.preventDefault();
        e.stopPropagation();
      }
    } else if (touchZoomState.pointers.size > 2 && touchZoomState.pinchActive) {
      endPinchZoom();
    }
  };

  const handlePointerMove = (e) => {
    if (e.pointerType !== "touch") return;
    if (!touchZoomState.pointers.has(e.pointerId)) return;
    touchZoomState.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (touchZoomState.pinchActive) {
      const points = getTouchPoints();
      if (!points) {
        if (touchZoomState.pointers.size === 1) {
          const remaining = touchZoomState.pointers.entries().next().value;
          endPinchZoom({ unlock: false });
          if (remaining) {
            const [remainingId, remainingPoint] = remaining;
            const started = startTouchPan(remainingId, remainingPoint);
            if (!started) {
              setPlotFixedRange(false);
            }
          } else {
            setPlotFixedRange(false);
          }
          e.preventDefault();
          e.stopPropagation();
        } else {
          endPinchZoom();
        }
        return;
      }
      const [p1, p2] = points;
      const distance = Math.hypot(p1.x - p2.x, p1.y - p2.y);
      if (!Number.isFinite(distance) || distance <= 0) return;
      touchZoomState.pending = {
        midX: (p1.x + p2.x) / 2,
        midY: (p1.y + p2.y) / 2,
        distance
      };
      schedulePinchZoom();
      e.preventDefault();
      e.stopPropagation();
      return;
    }
    if (touchZoomState.panActive) {
      if (e.pointerId !== touchZoomState.panPointerId) return;
      touchZoomState.panPending = { x: e.clientX, y: e.clientY };
      scheduleTouchPan();
      e.preventDefault();
      e.stopPropagation();
    }
  };

  const handlePointerUp = (e) => {
    if (e.pointerType !== "touch") return;
    touchZoomState.pointers.delete(e.pointerId);
    if (plotDiv.releasePointerCapture) {
      try {
        plotDiv.releasePointerCapture(e.pointerId);
      } catch (err) {
        // Ignore if capture isn't supported.
      }
    }
    if (touchZoomState.pinchActive && touchZoomState.pointers.size < 2) {
      if (touchZoomState.pointers.size === 1) {
        const remaining = touchZoomState.pointers.entries().next().value;
        endPinchZoom({ unlock: false });
        if (remaining) {
          const [remainingId, remainingPoint] = remaining;
          const started = startTouchPan(remainingId, remainingPoint);
          if (!started) {
            setPlotFixedRange(false);
          }
        } else {
          setPlotFixedRange(false);
        }
      } else {
        endPinchZoom();
      }
      return;
    }
    if (touchZoomState.panActive && e.pointerId === touchZoomState.panPointerId) {
      endTouchPan();
    }
  };

  plotDiv.addEventListener("pointerdown", handlePointerDown, { passive: false, capture: true });
  plotDiv.addEventListener("pointermove", handlePointerMove, { passive: false, capture: true });
  plotDiv.addEventListener("pointerup", handlePointerUp, { passive: true, capture: true });
  plotDiv.addEventListener("pointercancel", handlePointerUp, { passive: true, capture: true });
  plotDiv.addEventListener("lostpointercapture", handlePointerUp, { passive: true, capture: true });
}

function zoomPlot(factor) {
  if (!plotDiv.layout?.xaxis || !plotDiv.layout?.yaxis) return;
  const lx = plotDiv.layout.xaxis;
  const ly = plotDiv.layout.yaxis;
  if (!lx.range || !ly.range) {
    Plotly.relayout(plotDiv, {
      "xaxis.autorange": true,
      "yaxis.autorange": true
    });
  }
  const xRange = lx.range ? lx.range.slice() : [-1, 1];
  const yRange = ly.range ? ly.range.slice() : [-1, 1];
  const xCenter = (xRange[0] + xRange[1]) / 2;
  const yCenter = (yRange[0] + yRange[1]) / 2;
  const xHalf = (xRange[1] - xRange[0]) / 2 * factor;
  const yHalf = (yRange[1] - yRange[0]) / 2 * factor;
  const newX = [xCenter - xHalf, xCenter + xHalf];
  const newY = [yCenter - yHalf, yCenter + yHalf];
  Plotly.relayout(plotDiv, {
    "xaxis.range": newX,
    "yaxis.range": newY
  });
}

zoomInBtn.addEventListener("click", () => zoomPlot(0.7));
zoomOutBtn.addEventListener("click", () => zoomPlot(1.3));

function toggleAbout(show) {
  aboutOpen = show;
  if (show) {
    aboutOverlay.classList.add("active");
    aboutOverlay.removeAttribute("hidden");
  } else {
    aboutOverlay.classList.remove("active");
    aboutOverlay.setAttribute("hidden", "hidden");
  }
}

aboutBtn.addEventListener("click", () => toggleAbout(true));
closeAboutBtn.addEventListener("click", () => toggleAbout(false));
aboutOverlay.addEventListener("click", (e) => {
  if (e.target === aboutOverlay || e.target.classList.contains("about-backdrop")) {
    toggleAbout(false);
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && aboutOpen) toggleAbout(false);
});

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

initDatasetControls();
