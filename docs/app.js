// Team 54 — Hi!ckathon 2026. Vanilla JS: theme, menu, score-path chart, comparator calculator, tabs, sorting, lightbox.
(function () {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));

  // ---------- theme (remembered per viewer, safe if storage is blocked)
  const root = document.documentElement;
  try { const t = localStorage.getItem("theme"); if (t) root.dataset.theme = t; } catch (e) { /* ignore */ }
  $(".theme-btn").addEventListener("click", () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* ignore */ }
    drawChart(current);
  });

  // ---------- mobile menu
  const menuBtn = $(".menu-btn"), nav = $(".nav");
  menuBtn.addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(open));
  });
  $$(".nav a").forEach(a => a.addEventListener("click", () => nav.classList.remove("open")));

  // active section in the nav
  const links = new Map($$(".nav a").map(a => [a.getAttribute("href").slice(1), a]));
  const spy = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting && links.has(e.target.id)) {
        links.forEach(l => l.classList.remove("active"));
        links.get(e.target.id).classList.add("active");
      }
    });
  }, { rootMargin: "-40% 0px -55% 0px" });
  links.forEach((_, id) => { const s = document.getElementById(id); if (s) spy.observe(s); });

  // ---------- score path (leaderboard records only)
  const DATA = {
    valence: [
      ["s01", 0.27, "Raw NRC lexicon mean"],
      ["s03", 0.34, "Shrinkage of short speeches toward the mean"],
      ["s04", 0.40, "Right scale (mean / spread) found"],
      ["s05", 0.44, "Negation and intensifiers"],
      ["s07", 0.46, "GloVe prior blended in"],
      ["s09", 0.50, "Second measure on the original French text"],
      ["s10", 0.54, "French stems, courtesy filter, VADER"],
      ["s13", 0.56, "No trained model at all, k and VADER tuned"],
      ["s21b", 0.58, "Per-parliament calibration from probes"],
      ["s24", 0.60, "GloVe distillation (30 %)"],
      ["s26b", 0.61, "Second distillation: TF-IDF + ridge on the words"],
      ["s38", 0.64, "Speech length (short speeches score higher), found by probe s37"]
    ],
    arousal: [
      ["s01", 0.13, "Raw NRC lexicon mean"],
      ["s05", 0.40, "Composite of weakly correlated signals (lexicon, punctuation, heat, procedure)"],
      ["s09", 0.43, "Composite refined"],
      ["s13", 0.46, "Prediction spread tuned"],
      ["s16", 0.49, "GloVe distillation"],
      ["s27", 0.51, "Per-chamber calibration from probes"],
      ["s30", 0.53, "Three views: base, GloVe, TF-IDF"],
      ["s36", 0.58, "Speech length (short speeches are more aroused), found by probe s35"],
      ["s38", 0.60, "Sitting heat + very short speeches"]
    ]
  };
  const svg = $("#path-chart"), tip = $("#path-tip");
  let current = "valence";
  const NS = "http://www.w3.org/2000/svg";
  const el = (n, a) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); return e; };

  function drawChart(series) {
    current = series;
    const d = DATA[series], W = 760, H = 320, m = { l: 56, r: 24, t: 24, b: 40 };
    const x = i => m.l + (i * (W - m.l - m.r)) / (d.length - 1);
    const y = v => m.t + (1 - v / 0.7) * (H - m.t - m.b);
    svg.innerHTML = "";
    for (let v = 0; v <= 0.7001; v += 0.1) {
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid" }));
      const t = el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", class: "axis-label" });
      t.textContent = v.toFixed(1); svg.appendChild(t);
    }
    const pts = d.map((p, i) => [x(i), y(p[1])]);
    svg.appendChild(el("path", { class: "area", d: `M${pts[0][0]},${y(0)} L` + pts.map(p => p.join(",")).join(" L") + ` L${pts[pts.length - 1][0]},${y(0)} Z` }));
    svg.appendChild(el("path", { class: "line", d: "M" + pts.map(p => p.join(",")).join(" L") }));
    d.forEach((p, i) => {
      const lab = el("text", { x: pts[i][0], y: H - m.b + 18, "text-anchor": "middle", class: "axis-label" });
      lab.textContent = p[0]; svg.appendChild(lab);
      const val = el("text", { x: pts[i][0], y: pts[i][1] - 12, "text-anchor": "middle", class: "val" });
      val.textContent = p[1].toFixed(2); svg.appendChild(val);
      const c = el("circle", { cx: pts[i][0], cy: pts[i][1], r: 5, class: "pt", tabindex: 0 });
      const show = () => {
        $$(".pt", svg).forEach(q => q.classList.remove("on")); c.classList.add("on");
        const box = svg.getBoundingClientRect(), k = box.width / W;
        tip.innerHTML = `<b>${p[0]} · ${p[1].toFixed(2)}</b><br>${p[2]}`;
        tip.style.left = Math.min(Math.max(pts[i][0] * k + 12, 120), box.width - 120) + "px";
        tip.style.top = pts[i][1] * k + 12 + "px";
        tip.hidden = false;
      };
      c.addEventListener("mouseenter", show); c.addEventListener("focus", show); c.addEventListener("click", show);
      c.addEventListener("mouseleave", () => { tip.hidden = true; c.classList.remove("on"); });
      svg.appendChild(c);
    });
  }
  $$("#results .tab").forEach(b => b.addEventListener("click", () => {
    $$("#results .tab").forEach(t => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
    b.classList.add("active"); b.setAttribute("aria-selected", "true");
    tip.hidden = true; drawChart(b.dataset.series);
  }));
  drawChart("valence");

  // ---------- comparator calculator: d = sqrt(2(1-r)), possible move = d x [-0.13, +0.19]
  const rIn = $("#r-input"), rOut = $("#r-out");
  function calc() {
    const r = parseFloat(rIn.value), d = Math.sqrt(2 * (1 - r));
    const lo = -0.132 * d, hi = 0.19 * d;
    const verdict = d < 0.07 ? "below the 0.01 rounding: not worth a submission" : "visible: submit only with a reason to expect a gain";
    rOut.textContent = `r = ${r.toFixed(3)} → d = ${d.toFixed(3)} → possible move ${lo.toFixed(3)} to +${hi.toFixed(3)} (${verdict})`;
  }
  rIn.addEventListener("input", calc); calc();

  // ---------- notebook tabs
  $$(".nb-tabs .tab").forEach(b => b.addEventListener("click", () => {
    $$(".nb-tabs .tab").forEach(t => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
    b.classList.add("active"); b.setAttribute("aria-selected", "true");
    $$(".nb-panel").forEach(p => { p.hidden = p.id !== b.dataset.nb; });
  }));

  // ---------- sortable table
  $$("table.sortable").forEach(tbl => {
    $$("th", tbl).forEach((th, col) => {
      let asc = true;
      th.addEventListener("click", () => {
        const rows = $$("tbody tr", tbl);
        const key = r => { const t = r.children[col].textContent; const n = parseFloat(t.split("→").pop()); return isNaN(n) ? t : n; };
        rows.sort((a, b) => { const A = key(a), B = key(b); return (A > B ? 1 : A < B ? -1 : 0) * (asc ? 1 : -1); });
        asc = !asc; rows.forEach(r => tbl.tBodies[0].appendChild(r));
      });
    });
  });

  // ---------- lightbox
  const lb = $(".lightbox"), lbImg = $("img", lb);
  $$(".zoomable img").forEach(img => img.addEventListener("click", () => { lbImg.src = img.src; lbImg.alt = img.alt; lb.hidden = false; }));
  const close = () => { lb.hidden = true; lbImg.src = ""; };
  lb.addEventListener("click", e => { if (e.target !== lbImg) close(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") close(); });
})();
