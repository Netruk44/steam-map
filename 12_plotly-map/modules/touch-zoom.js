import { State } from "./state.js";
import { clamp } from "./utils.js";

let plotDiv = null;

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

export function initTouchZoom({ plotDiv: plotElement }) {
  plotDiv = plotElement;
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
  if (!State.plotInitialized) return;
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

export function wirePlotTouchZoom() {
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
