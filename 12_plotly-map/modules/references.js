import { State } from "./state.js";
import { selectPointByIndex, isIndexVisible, refreshFilteredPlot } from "./plot.js";
import { loadReferences, saveReferences, referenceSymbols, referenceColors } from "./reference-store.js";

const $ = id => document.getElementById(id);

function setPanelOpen(open) {
  $("references-panel").hidden = !open;
  if (open) {
    document.getElementById("filters-panel").hidden = true;
    document.getElementById("filters-btn").setAttribute("aria-expanded", "false");
  }
  $("references-btn").setAttribute("aria-expanded", String(open));
}

function commit({ render = true } = {}) {
  try {
    saveReferences(localStorage, State.references);
    $("references-status").textContent = "";
  } catch {
    $("references-status").textContent = "Pins work for this visit, but could not be saved in this browser.";
  }
  refreshFilteredPlot();
  if (render) renderReferences();
}

export function renderReferences() {
  const selected = State.pendingSelection;
  const pinned = selected && State.references.some(pin => pin.appid === String(selected.appid));
  $("pin-reference-btn").disabled = !selected || State.datasetLoading;
  $("pin-reference-btn").textContent = pinned ? "Edit pin" : "Pin game";
  $("pins-button-label").textContent = `(${State.references.length})`;
  $("references-btn").setAttribute("aria-label", `Pins (${State.references.length})`);
  $("references-btn").title = `Pins (${State.references.length})`;
  $("references-hint").hidden = State.references.length > 0;
  const list = $("reference-list");
  list.replaceChildren();
  for (const pin of State.references) {
    const index = State.indexByAppId.get(pin.appid);
    const title = index == null ? pin.label : State.labels[index];
    const row = document.createElement("div");
    row.className = "reference-row";
    const jump = document.createElement("button");
    jump.type = "button";
    jump.className = "button button-row reference-jump";
    jump.textContent = title;
    jump.disabled = index == null || State.datasetLoading || (!State.filters.keepPins && !isIndexVisible(index));
    jump.addEventListener("click", () => selectPointByIndex(index, { recenter: true }));
    row.append(jump);
    if (index == null || !isIndexVisible(index)) {
      const missing = document.createElement("small");
      missing.textContent = index == null ? "Unavailable in this dataset" : "Outside filters";
      row.append(missing);
    }
    const controls = document.createElement("div");
    controls.className = "reference-style";
    const symbolLabel = document.createElement("label");
    symbolLabel.textContent = "Symbol ";
    const symbol = document.createElement("select");
    symbol.className = "field";
    symbol.setAttribute("aria-label", `Symbol for ${title}`);
    for (const name of referenceSymbols) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name === "triangle-up" ? "Triangle" : name[0].toUpperCase() + name.slice(1);
      symbol.append(option);
    }
    symbol.value = pin.symbol;
    symbol.addEventListener("change", () => { pin.symbol = symbol.value; commit({ render: false }); });
    symbolLabel.append(symbol);
    const colorLabel = document.createElement("label");
    colorLabel.textContent = "Color ";
    const color = document.createElement("input");
    color.type = "color";
    color.className = "field";
    color.value = pin.color;
    color.setAttribute("aria-label", `Color for ${title}`);
    color.addEventListener("change", () => { pin.color = color.value; commit({ render: false }); });
    colorLabel.append(color);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "button button-compact";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove pin ${title}`);
    remove.addEventListener("click", () => {
      State.references = State.references.filter(item => item.appid !== pin.appid);
      commit();
      $("references-btn").focus();
    });
    symbol.disabled = color.disabled = remove.disabled = State.datasetLoading;
    controls.append(symbolLabel, colorLabel, remove);
    row.append(controls);
    list.append(row);
  }
}

export function initReferences() {
  try { State.references = loadReferences(localStorage); }
  catch { State.references = []; }
  $("references-btn").addEventListener("click", () => setPanelOpen($("references-panel").hidden));
  $("close-references-btn").addEventListener("click", () => {
    setPanelOpen(false);
    $("references-btn").focus();
  });
  $("pin-reference-btn").addEventListener("click", () => {
    const selection = State.pendingSelection;
    if (!selection || State.datasetLoading) return;
    const appid = String(selection.appid);
    if (!State.references.some(pin => pin.appid === appid)) {
      State.references.push({ appid, label: selection.label, symbol: "star",
        color: referenceColors[State.references.length % referenceColors.length] });
      commit();
    }
    setPanelOpen(true);
    $("close-references-btn").focus();
  });
  document.addEventListener("map-selection-change", renderReferences);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !$("references-panel").hidden) {
      setPanelOpen(false);
      $("references-btn").focus();
    }
  });
  renderReferences();
}
