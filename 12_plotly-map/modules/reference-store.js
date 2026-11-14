export const referenceStorageKey = "steam-map-references-v1";
export const referenceSymbols = ["star", "diamond", "square", "triangle-up", "cross", "circle"];
export const referenceColors = ["#ffcc33", "#ff70b7", "#55e0ca", "#b39dff", "#ffffff"];

export function normalizeReferences(value) {
  if (value?.version !== 1 || !Array.isArray(value.references)) return [];
  const seen = new Set();
  return value.references.flatMap(pin => {
    if (!pin || !/^\d+$/.test(String(pin.appid)) || !Number.isSafeInteger(Number(pin.appid)) || Number(pin.appid) <= 0) return [];
    const appid = String(Number(pin.appid));
    if (seen.has(appid)) return [];
    seen.add(appid);
    return [{
      appid,
      label: typeof pin.label === "string" ? pin.label.slice(0, 500) : `Game ${appid}`,
      symbol: referenceSymbols.includes(pin.symbol) ? pin.symbol : "star",
      color: /^#[0-9a-f]{6}$/i.test(pin.color) ? pin.color : referenceColors[0]
    }];
  });
}

export function loadReferences(storage) {
  try { return normalizeReferences(JSON.parse(storage.getItem(referenceStorageKey))); }
  catch { return []; }
}

export function saveReferences(storage, references) {
  storage.setItem(referenceStorageKey, JSON.stringify({ version: 1, references }));
}
