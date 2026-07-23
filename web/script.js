/* ===========================================================================
   AntiDeepfaker — landing page interactions
   1. Before/after comparison sliders (drag / touch)
   2. Load real demo metrics + images; fall back to labelled PLACEHOLDER
      panels when the demo assets have not been generated yet.
   =========================================================================== */

(function () {
  "use strict";

  /* --- 1. Build the comparison sliders ---------------------------------- */

  function placeholderDataURI(label, sub) {
    const svg =
      `<svg xmlns='http://www.w3.org/2000/svg' width='512' height='512'>` +
      `<rect width='512' height='512' fill='#1b1f30'/>` +
      `<rect x='8' y='8' width='496' height='496' fill='none' stroke='#39406a' stroke-width='2' stroke-dasharray='10 8'/>` +
      `<text x='256' y='240' fill='#6b7190' font-family='sans-serif' font-size='30' font-weight='700' text-anchor='middle'>PLACEHOLDER</text>` +
      `<text x='256' y='280' fill='#8b93b8' font-family='sans-serif' font-size='18' text-anchor='middle'>${label}</text>` +
      `<text x='256' y='310' fill='#565d80' font-family='sans-serif' font-size='13' text-anchor='middle'>${sub}</text>` +
      `</svg>`;
    return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  }

  function imageExists(url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img.naturalWidth > 1);
      img.onerror = () => resolve(false);
      img.src = url;
    });
  }

  async function buildCompare(el) {
    const beforeSrc = el.dataset.before;
    const afterSrc = el.dataset.after;
    const labelA = el.dataset.labelA || "A";
    const labelB = el.dataset.labelB || "B";

    const [hasBefore, hasAfter] = await Promise.all([
      imageExists(beforeSrc),
      imageExists(afterSrc),
    ]);
    const real = hasBefore && hasAfter;
    if (!real) showNotice();

    const src = (ok, url, lbl) =>
      ok ? url : placeholderDataURI(lbl, "run make_demo_assets.py");

    el.innerHTML =
      `<img class="before-img" alt="${labelA}" src="${src(hasBefore, beforeSrc, labelA)}">` +
      `<div class="after-clip"><img alt="${labelB}" src="${src(hasAfter, afterSrc, labelB)}"></div>` +
      `<span class="lbl lbl-a">${labelA}</span>` +
      `<span class="lbl lbl-b">${labelB}</span>` +
      `<div class="handle"><span>⇆</span></div>`;

    const clip = el.querySelector(".after-clip");
    const handle = el.querySelector(".handle");
    const afterImg = clip.querySelector("img");

    // keep the clipped (after) image aligned to the container width
    function sizeAfter() { afterImg.style.width = el.clientWidth + "px"; }
    sizeAfter();
    window.addEventListener("resize", sizeAfter);

    function setPos(clientX) {
      const rect = el.getBoundingClientRect();
      let pct = ((clientX - rect.left) / rect.width) * 100;
      pct = Math.max(0, Math.min(100, pct));
      clip.style.width = pct + "%";
      handle.style.left = pct + "%";
    }

    let dragging = false;
    const start = (e) => { dragging = true; move(e); };
    const end = () => { dragging = false; };
    const move = (e) => {
      if (!dragging) return;
      const x = e.touches ? e.touches[0].clientX : e.clientX;
      setPos(x);
      if (e.cancelable) e.preventDefault();
    };

    el.addEventListener("mousedown", start);
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", end);
    el.addEventListener("touchstart", start, { passive: false });
    el.addEventListener("touchmove", move, { passive: false });
    el.addEventListener("touchend", end);
  }

  let noticeShown = false;
  function showNotice() {
    if (noticeShown) return;
    noticeShown = true;
    const n = document.getElementById("demoNotice");
    if (n) n.classList.add("show");
  }

  /* --- 2. Load real metrics from metrics.json --------------------------- */

  function fmt(key, value) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    switch (key) {
      case "ssim_imperceptibility":
        return value.toFixed(3);
      case "protection_score":
        return Math.round(value * 100) + "%";
      case "max_perturbation_255":
        return value.toFixed(0);
      case "mean_perturbation_255":
        return value.toFixed(2);
      default:
        return String(value);
    }
  }

  async function loadMetrics() {
    let data = null;
    try {
      const res = await fetch("assets/demo/metrics.json", { cache: "no-store" });
      if (res.ok) data = await res.json();
    } catch (_) { /* not generated yet */ }

    if (!data) { showNotice(); return; }

    document.querySelectorAll("#metrics [data-m]").forEach((node) => {
      const key = node.dataset.m;
      if (!(key in data) || data[key] === null) return;
      const small = node.querySelector("small");
      node.textContent = fmt(key, data[key]);
      if (small) node.appendChild(small); // preserve the "/255" suffix
    });
  }

  /* --- init ------------------------------------------------------------- */
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("[data-compare]").forEach(buildCompare);
    loadMetrics();
  });
})();
