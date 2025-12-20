let banner = null;
let imagePopover = null;
let imagePopoverImg = null;
let activeImageAnchor = null;
let popoverHideTimer = null;
const touchPressMap = new WeakMap();

export function initImagePopover({ bannerEl }) {
  banner = bannerEl;
  if (!imagePopover) {
    imagePopover = document.createElement("div");
    imagePopover.id = "image-popover";
    imagePopover.setAttribute("hidden", "hidden");
    imagePopoverImg = document.createElement("img");
    imagePopover.appendChild(imagePopoverImg);
    document.body.appendChild(imagePopover);
  }
  document.addEventListener("pointerdown", (e) => {
    if (imagePopover.hasAttribute("hidden")) return;
    if (activeImageAnchor && activeImageAnchor.contains(e.target)) return;
    hideImagePopover();
  });
  window.addEventListener("resize", hideImagePopover);
  window.addEventListener("scroll", hideImagePopover, true);
}

export function hideImagePopover() {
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

export function positionImagePopover(anchorRect, naturalWidth, naturalHeight) {
  const bannerRect = banner.getBoundingClientRect();
  const padding = 12;
  const popoverInset = 6;
  let width = naturalWidth || 400;
  let height = naturalHeight || 225;
  const maxContentWidth = Math.max(120, window.innerWidth - padding * 2 - popoverInset * 2);
  const maxContentHeight = Math.max(
    120,
    Math.min(window.innerHeight - padding * 2, bannerRect.top - padding) - popoverInset * 2
  );
  const scale = Math.min(1, maxContentWidth / width, maxContentHeight / height);
  if (Number.isFinite(scale) && scale > 0 && scale < 1) {
    width = Math.round(width * scale);
    height = Math.round(height * scale);
  }
  const popoverWidth = width + popoverInset * 2;
  const popoverHeight = height + popoverInset * 2;
  let left = anchorRect.left + (anchorRect.width / 2) - (popoverWidth / 2);
  left = Math.max(padding, Math.min(left, window.innerWidth - popoverWidth - padding));
  let top = bannerRect.top - popoverHeight - 10;
  if (!Number.isFinite(top) || top < padding) {
    top = padding;
  }
  imagePopover.style.width = `${popoverWidth}px`;
  imagePopover.style.height = `${popoverHeight}px`;
  imagePopover.style.left = `${left}px`;
  imagePopover.style.top = `${top}px`;
}

export function showImagePopover(src, anchorEl) {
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

export function wireImagePreview(imgEl) {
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
    if (travel > 8) return;
    if (activeImageAnchor === imgEl && !imagePopover.hasAttribute("hidden")) {
      hideImagePopover();
    } else {
      showImagePopover(imgEl.src, imgEl);
    }
  });
  imgEl.addEventListener("pointercancel", () => touchPressMap.delete(imgEl));
}
