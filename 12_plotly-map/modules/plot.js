import {
  highlightColor,
  highlightSize,
  highlightSizeScale,
  smallSize,
  defaultSize
} from "./config.js";
import { State } from "./state.js";
import { hoverFill, reviewToColor, reviewToSize } from "./utils.js";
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
    "marker.size": [[outlineSize + 2.5]]
  }, [1]);
}

export function buildPlotTraces() {
  return [
    {
      x: State.xs,
      y: State.ys,
      text: State.labels,
      hoverinfo: "text",
      mode: "markers",
      type: "scattergl",
      marker: {
        size: State.baseSizes,
        color: State.baseColors,
        line: {
          color: State.baseLineColors,
          width: 0.6
        }
      },
      hoverlabel: {
        bgcolor: State.baseHoverColors,
        bordercolor: State.baseHoverColors,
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

export function resetStyles() {
  if (!State.plotInitialized || !State.n) return;
  State.currentSizes = State.baseSizes.slice();
  Plotly.restyle(plotDiv, {
    "marker.color": [State.baseColors],
    "marker.size": [State.currentSizes],
    "hoverlabel.bgcolor": [State.baseHoverColors],
    "hoverlabel.bordercolor": [State.baseHoverColors]
  }, [0]);
  if (State.selectedIndex != null) {
    updateSelectionMarker(State.selectedIndex);
  }
}

export function applySearch(query) {
  if (!State.plotInitialized || !State.n) return;
  const q = query.toLowerCase().trim();
  if (!q || q.length < 2) {
    State.lastQuery = q;
    resetStyles();
    return;
  }
  if (q === State.lastQuery) return;
  State.lastQuery = q;
  const colors = new Array(State.n);
  const sizes = new Array(State.n);
  const hoverColors = new Array(State.n);
  for (let i = 0; i < State.n; i++) {
    const text = String(State.labels[i]).toLowerCase();
    if (text.includes(q)) {
      colors[i] = highlightColor;
      sizes[i] = highlightSize;
      hoverColors[i] = hoverFill(highlightColor);
    } else {
      colors[i] = State.baseColors[i];
      sizes[i] = smallSize;
      hoverColors[i] = State.baseHoverColors[i];
    }
  }
  State.currentSizes = sizes;
  Plotly.restyle(plotDiv, {
    "marker.color": [colors],
    "marker.size": [State.currentSizes],
    "hoverlabel.bgcolor": [hoverColors],
    "hoverlabel.bordercolor": [hoverColors]
  }, [0]);
  if (State.selectedIndex != null) {
    updateSelectionMarker(State.selectedIndex);
  }
}

export function wirePlotClickHandler() {
  plotDiv.on("plotly_click", async (evt) => {
    const pt = evt.points && evt.points[0];
    if (!pt) return;
    const idx = pt.pointIndex;
    const appid = Array.isArray(State.appids) ? State.appids[idx] : null;
    if (appid == null) return;
    const url = `https://store.steampowered.com/app/${appid}/`;
    State.pendingSelection = { appid, label: State.labels[idx], url };
    showSelectionLoading({ label: State.labels[idx] });
    const requestId = ++State.selectionRequestId;
    try {
      const appJson = await fetchAppJson(appid);
      if (requestId === State.selectionRequestId) {
        renderSelectionDetails(appid, State.labels[idx], appJson);
      }
    } catch (err) {
      console.error(err);
      if (requestId === State.selectionRequestId) {
        renderSelectionError(appid, State.labels[idx]);
      }
    }
    State.selectedIndex = idx;
    updateSelectionMarker(idx);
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
