import {
  highlightColor,
  highlightSize,
  highlightSizeScale,
  smallSize,
  defaultSize,
  TRACE
} from "./config.js";
import { State } from "./state.js";
import { hoverFill, reviewToColor, reviewToSize, normalizeSearchText } from "./utils.js";
import { fetchAppJson } from "./network.js";
import {
  renderSelectionDetails,
  renderSelectionError,
  showSelectionLoading
} from "./ui-renderer.js";

let plotDiv = null;

export function initPlot({ plotDiv: plotElement }) {
  plotDiv = plotElement;
}

export function recomputeBaseStyles() {
  State.indexByAppId = new Map(State.appids.map((id, i) => [String(id), i]));
  State.baseColors = Array.from({ length: State.n }, (_, i) => reviewToColor(State.reviewScores?.[i]));
  State.baseLineColors = State.baseColors.slice();
  State.baseHoverColors = State.baseColors.map(hoverFill);
  State.baseSizes = Array.from({ length: State.n }, (_, i) => reviewToSize(State.totalReviews?.[i]));
  State.currentSizes = State.baseSizes.slice();
}

function getSelectionSize(idx) {
  const raw = Array.isArray(State.currentSizes) ? State.currentSizes[idx] : State.currentSizes;
  const baseSize = Number.isFinite(Number(raw)) ? Number(raw) : defaultSize;
  return Math.max(baseSize * highlightSizeScale, baseSize + 3);
}

export function updateSelectionMarker(idx) {
  if (idx == null) return;
  const outlineSize = getSelectionSize(idx);
  Plotly.restyle(plotDiv, {
    x: [[State.xs[idx]]],
    y: [[State.ys[idx]]],
    text: [[State.labels[idx]]],
    "marker.size": [[Math.max(25, outlineSize + 2.5)]],
    customdata: [[String(State.appids[idx])]]
  }, [TRACE.selection]);
}

function centerPlotOnIndex(idx) {
  if (!plotDiv) return;
  const x = State.xs[idx];
  const y = State.ys[idx];
  if (!Number.isFinite(x) || !Number.isFinite(y)) return;
  const fullLayout = plotDiv._fullLayout;
  const lx = fullLayout?.xaxis || plotDiv.layout?.xaxis;
  const ly = fullLayout?.yaxis || plotDiv.layout?.yaxis;
  const xRange = lx?.range ? lx.range.slice() : null;
  const yRange = ly?.range ? ly.range.slice() : null;
  const xSpan = xRange ? Math.abs(xRange[1] - xRange[0]) : 1;
  const ySpan = yRange ? Math.abs(yRange[1] - yRange[0]) : 1;
  Plotly.relayout(plotDiv, {
    "xaxis.range": [x - xSpan / 2, x + xSpan / 2],
    "yaxis.range": [y - ySpan / 2, y + ySpan / 2]
  });
}

function pointsFor(indices) {
  return {
    x: indices.map(i => State.xs[i]),
    y: indices.map(i => State.ys[i]),
    text: indices.map(i => State.labels[i]),
    customdata: indices.map(i => String(State.appids[i]))
  };
}

function referencePoints() {
  const pins = State.references.filter(pin => State.indexByAppId.has(pin.appid));
  return {
    ...pointsFor(pins.map(pin => State.indexByAppId.get(pin.appid))),
    marker: {
      size: 19,
      color: pins.map(pin => pin.color),
      symbol: pins.map(pin => pin.symbol),
      line: { color: "#0b141a", width: 2 }
    }
  };
}

export function buildPlotTraces() {
  const foreground = {
    x: [], y: [], text: [], customdata: [],
    mode: "markers", type: "scattergl", hoverinfo: "text", showlegend: false
  };
  return [
    {
      x: State.xs, y: State.ys, text: State.labels,
      customdata: State.appids.map(String),
      hoverinfo: "text", mode: "markers", type: "scattergl",
      marker: {
        size: State.baseSizes, color: State.baseColors,
        line: { color: State.baseLineColors, width: 0.6 }
      },
      hoverlabel: {
        bgcolor: State.baseHoverColors, bordercolor: State.baseHoverColors,
        font: { color: "#0b141a", family: "'Space Grotesk','Segoe UI',sans-serif" }
      }
    },
    {
      ...foreground, name: "Search matches",
      marker: { size: highlightSize, color: highlightColor, line: { color: "#0b141a", width: 1.5 } }
    },
    { ...foreground, name: "Pins", ...referencePoints() },
    {
      ...foreground, name: "Selection",
      marker: {
        size: 23, symbol: "circle-open", color: "#ffd700",
        line: { color: "#ffd700", width: 3 }
      }
    }
  ];
}

function restylePoints(points, trace) {
  // Plotly's outer arrays select traces; the inner arrays select their points.
  return Plotly.restyle(plotDiv,
    Object.fromEntries(Object.entries(points).map(([key, value]) => [key, [value]])), [trace]);
}

export function updateReferenceMarkers() {
  if (!State.plotInitialized) return;
  return restylePoints(referencePoints(), TRACE.references);
}

export function resetStyles() {
  if (!State.plotInitialized || !State.n) return;
  State.currentSizes = State.baseSizes.slice();
  Plotly.restyle(plotDiv, { "marker.size": [State.currentSizes] }, [TRACE.background]);
  restylePoints(pointsFor([]), TRACE.search);
  if (State.selectedIndex != null) updateSelectionMarker(State.selectedIndex);
}

export function applySearch(query) {
  if (!State.plotInitialized || !State.n) return;
  const q = normalizeSearchText(query);
  if (!q || q.length < 2) {
    State.lastQuery = q;
    State.searchResults = [];
    State.searchIndex = -1;
    resetStyles();
    return;
  }
  if (q === State.lastQuery) return;
  State.lastQuery = q;
  const results = [];
  for (let i = 0; i < State.n; i++) {
    const text = State.labelsLower?.[i] ?? normalizeSearchText(State.labels[i]);
    if (text.includes(q)) results.push(i);
  }
  State.searchResults = results;
  State.searchIndex = -1;
  State.currentSizes = Array(State.n).fill(smallSize);
  for (const i of results) State.currentSizes[i] = highlightSize;
  // Keep coordinates and identity stable in the background. Matches are redrawn
  // in a later trace so background points cannot cover their highlight.
  Plotly.restyle(plotDiv, { "marker.size": [Array(State.n).fill(smallSize)] }, [TRACE.background]);
  restylePoints(pointsFor(results), TRACE.search);
  if (State.selectedIndex != null) updateSelectionMarker(State.selectedIndex);
}

export async function selectPointByIndex(idx, { recenter = false } = {}) {
  if (idx == null || !Number.isFinite(Number(idx))) return;
  const index = Number(idx);
  if (!Number.isInteger(index) || index < 0 || index >= State.n || State.datasetLoading) return;
  const appid = Array.isArray(State.appids) ? State.appids[index] : null;
  if (appid == null) return;
  const label = State.labels[index];
  const url = `https://store.steampowered.com/app/${appid}/`;
  State.pendingSelection = { appid, label, url };
  State.selectedIndex = index;
  updateSelectionMarker(index);
  showSelectionLoading({ label });
  if (recenter) {
    centerPlotOnIndex(index);
  }
  const requestId = ++State.selectionRequestId;
  try {
    const appJson = await fetchAppJson(appid);
    if (requestId === State.selectionRequestId) {
      renderSelectionDetails(appid, label, appJson);
    }
  } catch (err) {
    console.error(err);
    if (requestId === State.selectionRequestId) {
      renderSelectionError(appid, label);
    }
  }
}

export function wirePlotClickHandler() {
  plotDiv.on("plotly_click", async (evt) => {
    const pt = evt.points && evt.points[0];
    if (!pt) return;
    const idx = State.indexByAppId.get(String(pt.customdata));
    if (idx != null) selectPointByIndex(idx);
  });
}

export function zoomPlot(factor) {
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
