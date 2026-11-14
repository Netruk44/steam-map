import { TRACE } from "./config.js";
import { State } from "./state.js";
import { hideImagePopover, wireImagePreview } from "./ui-popover.js";

let banner = null;
let bannerTitle = null;
let bannerDetail = null;
let bannerPlatforms = null;
let bannerImages = null;
let bannerMeta = null;
let bannerTags = null;
let openLinkBtn = null;
let datasetStatusEl = null;
let datasetErrorEl = null;
let aboutOverlay = null;
let plotDiv = null;

export function initUiRenderer(elements) {
  banner = elements.banner;
  bannerTitle = elements.bannerTitle;
  bannerDetail = elements.bannerDetail;
  bannerPlatforms = elements.bannerPlatforms;
  bannerImages = elements.bannerImages;
  bannerMeta = elements.bannerMeta;
  bannerTags = elements.bannerTags;
  openLinkBtn = elements.openLinkBtn;
  datasetStatusEl = elements.datasetStatusEl;
  datasetErrorEl = elements.datasetErrorEl;
  aboutOverlay = elements.aboutOverlay;
  plotDiv = elements.plotDiv;
}

export function setDatasetStatus(text) {
  datasetStatusEl.textContent = text || "";
}

export function setDatasetError(text) {
  datasetErrorEl.textContent = text || "";
}

export function toggleAbout(show) {
  State.aboutOpen = show;
  if (show) {
    aboutOverlay.classList.add("active");
    aboutOverlay.removeAttribute("hidden");
  } else {
    aboutOverlay.classList.remove("active");
    aboutOverlay.setAttribute("hidden", "hidden");
  }
}

export function resetSelectionUi() {
  State.selectionRequestId++;
  State.pendingSelection = null;
  State.selectedIndex = null;
  if (State.plotInitialized) {
    Plotly.restyle(plotDiv, {
      x: [[]],
      y: [[]],
      "marker.size": [[]]
    }, [TRACE.selection]);
  }
  bannerTitle.textContent = "Select a point";
  bannerDetail.textContent = "";
  bannerPlatforms.innerHTML = "";
  bannerImages.innerHTML = "";
  bannerMeta.innerHTML = "";
  bannerTags.innerHTML = "";
  openLinkBtn.disabled = true;
  banner.hidden = true;
  document.dispatchEvent(new Event("map-selection-change"));
  hideImagePopover();
}

export function showSelectionLoading({ label }) {
  bannerTitle.textContent = label || "Selected item";
  bannerDetail.textContent = "Loading details…";
  bannerMeta.textContent = "";
  bannerPlatforms.innerHTML = "";
  bannerImages.innerHTML = "";
  bannerTags.innerHTML = "";
  openLinkBtn.disabled = false;
  banner.hidden = false;
  document.dispatchEvent(new Event("map-selection-change"));
}

export function renderSelectionError(appid, label) {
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
  renderImages(appid, label, []);
}

export function renderPlatforms(platformsList) {
  const normalized = Array.isArray(platformsList)
    ? platformsList.map((p) => String(p).toLowerCase())
    : [];
  const platIcons = [
    { key: "windows", src: "https://cdn.akamai.steamstatic.com/store/icons/icon_platform_win.svg", alt: "Windows" },
    { key: "mac", src: "https://cdn.akamai.steamstatic.com/store/icons/icon_platform_mac.svg", alt: "Mac" },
    { key: "linux", src: "https://cdn.akamai.steamstatic.com/store/icons/icon_platform_linux.svg", alt: "Linux" }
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

export function renderImages(appid, name, screenshots) {
  hideImagePopover();
  bannerImages.innerHTML = "";
  const imgUrls = [];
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
    img.loading = "lazy"
    bannerImages.appendChild(img);
    wireImagePreview(img);
  });
}

export function renderSelectionDetails(appid, label, data) {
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
  detailItems.forEach(({ label: detailLabel, value }) => {
    const pill = document.createElement("span");
    pill.className = "detail-pill";
    const strong = document.createElement("strong");
    strong.textContent = detailLabel;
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
