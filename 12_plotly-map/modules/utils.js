import { defaultColor, notEnoughDataColor, defaultSize } from "./config.js";

export function debounce(fn, delay) {
  let timeout;
  return (...args) => {
    clearTimeout(timeout);
    timeout = setTimeout(() => fn(...args), delay);
  };
}

export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function fetchJson(url) {
  return fetch(url).then((resp) => {
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
    return resp.json();
  });
}

export function shardPath(appid) {
  const s = String(appid);
  const first = s[0] || "0";
  const firstTwo = s.slice(0, 2) || first;
  return `${first}/${firstTwo}/${appid}.json`;
}

export function lerpHexColor(a, b, t) {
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

export function reviewToColor(review_score) {
  if (review_score == null) return defaultColor;
  const num = Number(review_score);
  if (!Number.isFinite(num)) return defaultColor;
  if (num <= 0) return notEnoughDataColor;
  const t = num / 10.0;
  if (t < 0.5) {
    const startColor = "#c85e2d";
    const endColor = "#B9A074";
    const adjustedT = Math.min(1.0, Math.max(0.0, (t - 0.25) * 4.0));
    return lerpHexColor(startColor, endColor, adjustedT);
  }
  const startColor = "#B9A074";
  const endColor = "#66C0F4";
  const adjustedT = Math.min(1.0, Math.max(0.0, (t - 0.5) * 4.0));
  return lerpHexColor(startColor, endColor, adjustedT);
}

export function parseColorToRgba(color) {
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

export function hoverFill(color) {
  const parsed = parseColorToRgba(color);
  if (!parsed) return "rgba(15, 26, 36, 0.85)";
  const alpha = Math.min(0.9, Math.max(0.6, (parsed.a ?? 1) * 2));
  return `rgba(${parsed.r}, ${parsed.g}, ${parsed.b}, ${alpha})`;
}

export function reviewToSize(total_reviews) {
  const requiredCountForDefaultSize = 100;
  const logN = Math.log10(5 + total_reviews) / Math.log10(1 + requiredCountForDefaultSize);
  return defaultSize * logN;
}

export function normalizeSearchText(value) {
  if (value == null) return "";
  const base = String(value).toLowerCase().normalize("NFKD");
  const withoutMarks = base.replace(/[\u0300-\u036f]/g, "");
  const normalized = withoutMarks
    .replace(/[’‘‛`´]/g, "'")
    .replace(/[“”„‟]/g, "\"")
    .replace(/[™®©]/g, "")
    .replace(/[\u2010-\u2015]/g, "-")
    .replace(/[^a-z0-9'"]+/g, " ");
  return normalized.trim().replace(/\s+/g, " ");
}
