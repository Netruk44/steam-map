import { sharedDataUrl } from "./config.js";
import { fetchJson, shardPath } from "./utils.js";
import { State } from "./state.js";

export async function fetchAppJson(appid) {
  const cache = State.appDataCache;
  if (cache.has(appid)) return cache.get(appid);
  const resp = await fetch(`${State.dataRoot}/${shardPath(appid)}`);
  if (!resp.ok) {
    throw new Error(`Failed to fetch app data for ${appid} (${resp.status})`);
  }
  const data = await resp.json();
  cache.set(appid, data);
  return data;
}

export function normalizeSharedMap(rawShared) {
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

export async function loadSharedData(root) {
  if (root === State.dataRoot && State.sharedByAppId) return State.sharedByAppId;
  return normalizeSharedMap(await fetchJson(root === "./data" ? sharedDataUrl : `${root}/shared.json`));
}

export function hydrateSharedArrays(appidList) {
  const labelsArr = new Array(appidList.length);
  const totalsArr = new Array(appidList.length);
  const scoresArr = new Array(appidList.length);
  for (let i = 0; i < appidList.length; i++) {
    const appid = appidList[i];
    const shared = State.sharedByAppId?.get(String(appid)) || {};
    labelsArr[i] = shared.label || `App ${appid}`;
    totalsArr[i] = Number.isFinite(Number(shared.total_reviews)) ? Number(shared.total_reviews) : -1;
    scoresArr[i] = Number.isFinite(Number(shared.review_score)) ? Number(shared.review_score) : -1;
  }
  return { labelsArr, totalsArr, scoresArr };
}
