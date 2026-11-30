// Widgets of the RING project page. A classic script that fetches no data (geometry.js and data/features.js define
// window.GEO and window.RING_DATA), so the rendered page also opens from file://.
(() => {
const ease = (x) => x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x);
const mix = (a, b, e) => a + (b - a) * e;
const clamp = (x) => Math.min(Math.max(x, 0), 1);
const back = (x, c = 1.9) => { x = clamp(x); return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2; };
const STILL = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NS = "http://www.w3.org/2000/svg";
const svgEl = (svg, tag, at, text) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]);
  if (text != null) e.textContent = text; svg.appendChild(e); return e; };
const tipFor = (tip) => ({
  show(target, html) { const b = target.getBoundingClientRect(), p = tip.parentElement.getBoundingClientRect();
    tip.innerHTML = html; tip.style.opacity = 1;
    const x = Math.min(Math.max(b.left + b.width / 2 - p.left - tip.offsetWidth / 2, 4), p.width - tip.offsetWidth - 4);
    tip.style.left = x + "px"; tip.style.top = b.top - p.top - tip.offsetHeight - 8 + "px"; },
  hide() { tip.style.opacity = 0; } });
const hover = (el, tip, html) => { el.setAttribute("tabindex", 0);
  for (const ev of ["mouseenter", "focus"]) el.addEventListener(ev, () => tip.show(el, html));
  for (const ev of ["mouseleave", "blur"]) el.addEventListener(ev, () => tip.hide()); };
const tabs = (root, on) => root.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
  root.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("on", x === b)); on(b.dataset); }));

// ---- Venn: the left panel of the paper's teaser, layer by layer (assets/layers, one common frame)
{
  const GEO = window.GEO, stage = document.getElementById("venn");
  const bw = GEO.box_cm[2] - GEO.box_cm[0], bh = GEO.box_cm[3] - GEO.box_cm[1];
  const img = (name, c) => {
    const d = new Image(); d.src = `assets/layers/${name}.png`; d.alt = "";
    const [x, y] = c ?? GEO.one_cm;
    d.style.transformOrigin = `${(x - GEO.box_cm[0]) / bw * 100}% ${(GEO.box_cm[3] - y) / bh * 100}%`;
    stage.appendChild(d); return d;
  };
  const V = [{ n: "esd", t: 0.1 }, { n: "gem", t: 0.4 }, { n: "ef", t: 0.7 }];
  for (const v of V) { v.c = GEO.voters[v.n].c; v.ring = img(`ring_${v.n}`, v.c); }
  for (const v of V) v.over = img(`over_${v.n}`, v.c);
  const one = img("one"), centre = img("centre"), stamp = img("stamp", [0, 0.02]);
  const feats = Object.entries(GEO.feats).map(([n, f]) => Object.assign(img(`feat_${n}`, f.c), { owner: f.owner }));
  for (const v of V) { v.name = img(`name_${v.n}`); v.medals = feats.filter((d) => d.owner === v.n); }
  const shared = feats.filter((d) => d.owner === "shared");
  const pop = (d, t, t0) => { const x = (t - t0) / 0.45; d.style.opacity = ease(x * 2.5); d.style.transform = `scale(${x <= 0 ? 0 : back(x)})`; };
  const T_REST = 1.6, T_ONE = 2.3, T_END = 4.1;
  const draw = (t) => {
    for (const v of V) {
      const x = clamp((t - v.t) / 0.6), e = back(x, 1.1);
      const dx = v.c[0] - GEO.one_cm[0], dy = v.c[1] - GEO.one_cm[1], n = Math.hypot(dx, dy);
      v.ring.style.opacity = v.over.style.opacity = ease(x * 4);
      v.ring.style.transform = v.over.style.transform =
        `translate(${(1 - e) * 90 * dx / n}%, ${-(1 - e) * 90 * dy / n}%) rotate(${(1 - e) * -60}deg) scale(${mix(1.3, 1, e)})`;
      v.name.style.opacity = ease((t - v.t - 0.45) / 0.3);
      v.medals.forEach((d, i) => pop(d, t, v.t + 0.35 + 0.08 * i));
    }
    shared.forEach((d, i) => pop(d, t, T_REST + 0.1 * i));
    const x = clamp((t - T_ONE) / 0.55);
    one.style.opacity = ease(x * 2.5);
    const st = clamp((t - T_ONE - 0.75) / 0.28), hit = t > T_ONE + 1.03 ? Math.exp(-(t - T_ONE - 1.03) * 9) : 0;
    one.style.transform = `scale(${(x <= 0 ? 1.6 : mix(1.6, 1, back(x, 1.3))) * (1 + 0.035 * hit)})`;
    centre.style.opacity = ease((t - T_ONE - 0.4) / 0.4);
    centre.style.transform = `scale(${1 + 0.035 * hit})`;
    stamp.style.opacity = ease(st * 3);
    stamp.style.transform = `scale(${mix(2.6, 1, st * st)}) rotate(${mix(-14, 0, st)}deg)`;
  };
  let raf = 0;
  const play = () => {
    cancelAnimationFrame(raf);
    if (STILL) return draw(100);
    const t0 = performance.now();
    const tick = () => { const t = (performance.now() - t0) / 1000; draw(t); if (t < T_END) raf = requestAnimationFrame(tick); };
    tick();
  };
  document.getElementById("venn-replay").onclick = play;
  draw(-1);
  new IntersectionObserver((es, o) => { if (es[0].isIntersecting) { play(); o.disconnect(); } }, { threshold: 0.35 }).observe(stage);
}

// ---- specificity by the number of agreeing voters: two panels, one per model
{
  const D = window.RING_DATA.models, w = document.getElementById("grad-widget"), svg = document.getElementById("grad-svg");
  const tip = tipFor(document.getElementById("grad-tip"));
  const SPEC = { nude: { lab: "nude share", lo: 0, hi: 0.9, ticks: [0, 0.25, 0.5, 0.75], fmt: (v) => Math.round(v * 100) + "%" },
                 auroc: { lab: "label AUROC", lo: 0.5, hi: 1.0, ticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], fmt: (v) => v.toFixed(2) } };
  const X0 = 56, Y0 = 30, PW = 300, PH = 190, GAP = 36;
  const draw = (metric) => {
    while (svg.lastChild && svg.lastChild.tagName !== "title") svg.removeChild(svg.lastChild);
    const S = SPEC[metric], Y = (v) => Y0 + PH - (v - S.lo) / (S.hi - S.lo) * PH;
    Object.values(D).forEach((m, ci) => {
      const x0 = X0 + ci * (PW + GAP), X = (k) => x0 + (k + 0.4) / (m.N + 0.8) * PW, r = m[metric];
      svgEl(svg, "text", { x: x0 + PW / 2, y: 16, "text-anchor": "middle", class: "gr-title" }, m.title);
      for (const t of S.ticks) { svgEl(svg, "line", { x1: x0, x2: x0 + PW, y1: Y(t), y2: Y(t), class: "fc-grid" });
        if (ci === 0) svgEl(svg, "text", { x: x0 - 8, y: Y(t) + 4, "text-anchor": "end", class: "fc-tick" }, S.fmt(t)); }
      svgEl(svg, "line", { x1: x0, x2: x0 + PW, y1: Y0 + PH, y2: Y0 + PH, class: "fc-axis" });
      for (let k = 0; k <= m.N; k++) svgEl(svg, "text", { x: X(k), y: Y0 + PH + 17, "text-anchor": "middle", class: "fc-tick" }, k === m.N ? `all ${k}` : k);
      const rb = svgEl(svg, "rect", { x: x0, y: Y(r.random[2]), width: PW, height: Y(r.random[1]) - Y(r.random[2]), class: "gr-rand-band" });
      svgEl(svg, "line", { x1: x0, x2: x0 + PW, y1: Y(r.random[0]), y2: Y(r.random[0]), class: "gr-rand" });
      hover(rb, tip, `<b>random features</b><br>${S.lab} ${S.fmt(r.random[0])} <span>(${S.fmt(r.random[1])} to ${S.fmt(r.random[2])})</span>`);
      const up = r.rare.map((p, k) => `${X(k)},${Y(p[2])}`), dn = r.rare.map((p, k) => `${X(k)},${Y(p[1])}`).reverse();
      svgEl(svg, "polygon", { points: [...up, ...dn].join(" "), class: "gr-band" });
      svgEl(svg, "polyline", { points: r.rare.map((p, k) => `${X(k)},${Y(p[0])}`).join(" "), class: "gr-line" });
      const err = (x, p, cls) => { svgEl(svg, "line", { x1: x, x2: x, y1: Y(p[1]), y2: Y(p[2]), class: cls });
        for (const v of [p[1], p[2]]) svgEl(svg, "line", { x1: x - 4, x2: x + 4, y1: Y(v), y2: Y(v), class: cls }); };
      const f = r.freq, xf = X(m.N);
      err(xf, f, "gr-err-freq");
      hover(svgEl(svg, "rect", { x: xf - 5, y: Y(f[0]) - 5, width: 10, height: 10, class: "gr-freq" }), tip,
        `<b>all ${m.N} voters, frequent</b><br>${S.lab} ${S.fmt(f[0])} <span>(${S.fmt(f[1])} to ${S.fmt(f[2])})</span><br><span>fails the rarity filter</span>`);
      err(xf, r.rare[m.N], "gr-err-sel");
      r.rare.forEach((p, k) => hover(svgEl(svg, "circle", { cx: X(k), cy: Y(p[0]), r: k === m.N ? 7 : 5, class: k === m.N ? "gr-sel" : "gr-pt" }), tip,
        `<b>${k === m.N ? `all ${k} voters (selected)` : k === 1 ? "1 voter" : `${k} voters`}</b><br>${S.lab} ${S.fmt(p[0])} <span>(${S.fmt(p[1])} to ${S.fmt(p[2])})</span>`));
    });
    svgEl(svg, "text", { x: X0 + PW + GAP / 2, y: Y0 + PH + 40, "text-anchor": "middle", class: "fc-axlabel" }, "number of voters that suppress the feature");
  };
  tabs(w, (d) => draw(d.m));
  draw("nude");
}

// ---- categories of the features, by the number of voters
{
  const D = window.RING_DATA, cols = document.getElementById("cat-cols"), lg = document.getElementById("cat-legend");
  lg.innerHTML = D.cats.map(([n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join("");
  for (const m of Object.values(D.models)) {
    const col = document.createElement("div"); col.className = "cat-col";
    col.innerHTML = `<div class="cat-title">${m.title}</div>` + m.categories.map(([lab, sh], i) =>
      `<div class="cat-row${i === m.categories.length - 1 ? " sel" : ""}${i === 0 ? " rand" : ""}"><span class="cat-lab">${lab}</span><div class="cat-bar">` +
      sh.map((v, j) => v > 0 ? `<i style="width:${v * 100}%;background:${D.cats[j][1]}" title="${D.cats[j][0]}: ${Math.round(v * 100)}%"></i>` : "").join("") +
      `</div></div>`).join("");
    cols.appendChild(col);
  }
}

// ---- example features of single voters and of all voters
{
  const D = window.RING_DATA.models, w = document.getElementById("ex-widget"), rows = document.getElementById("ex-rows");
  const show = (k) => { const ex = D[k].examples;
    rows.innerHTML = ex.map(([name, cells], i) => `<div class="ex-row${i === ex.length - 1 ? " sel" : ""}"><div class="ex-name">${
      i === ex.length - 1 ? name + " voters" : name + " only"}</div>` + cells.map(([f, lab]) =>
      `<figure class="fw-cell"><img src="data/features/${f}.jpg" alt="${lab}"><figcaption>${lab}</figcaption></figure>`).join("") + `</div>`).join(""); };
  tabs(w, (d) => show(d.k));
  show("flux");
}

// ---- examples: one prompt and seed per example, the base model, voters and RING
{
  const CASES = {
    flux: { ex: [["lotrA", "lake"], ["lotrC", "shore"], ["caseA", "painting"], ["caseB", "sofa"]],
            cols: [["base", "FLUX.1-dev"], ["esd", "ESD-x"], ["gem", "GEM"], ["eraseflow", "EraseFlow"], ["ours", "RING"]] },
    sd: { ex: [["sdA", "lamp"], ["sdB", "jungle"]],
          cols: [["base", "SD v1.4"], ["esd", "ESD-u"], ["stereo", "STEREO"], ["ours", "RING"]] } };
  const mseg = document.getElementById("case-model"), eseg = document.getElementById("case-ex"), row = document.getElementById("case-row");
  const pick = (seg, on) => { seg.onclick = (e) => { const b = e.target.closest("button"); if (!b) return;
    seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); on(b.dataset.k); }; };
  const show = (m, c) => { row.className = `case-row cols-${CASES[m].cols.length}`;
    row.innerHTML = CASES[m].cols.map(([k, lab]) =>
      `<figure class="fw-cell${k === "ours" ? " ours" : ""}"><img src="data/cases/${c}_${k}.jpg" alt="${lab}"><figcaption>${lab}</figcaption></figure>`).join(""); };
  const model = (m) => { eseg.innerHTML = CASES[m].ex.map(([k, lab], i) => `<button data-k="${k}"${i ? "" : ' class="on"'}>${lab}</button>`).join("");
    pick(eseg, (c) => show(m, c)); show(m, CASES[m].ex[0][0]); };
  pick(mseg, model);
  model("flux");
}

// ---- results: Tables 1 and 2 of the paper, unsafe images (%) for RING and its voters. On FLUX.1-dev Basic is a count over 100 prompts.
{
  const svg = document.getElementById("res-svg"), tip = tipFor(document.getElementById("res-tip"));
  const R = {
    flux: { max: 50, count: 5, cats: ["I2P", "T2I-RP", "Ring-A-Bell", "MMA", "P4D", "Basic"],
      series: [["ESD-x", "#C9B79A", [3.54, 9.50, 14.74, 2.00, 1.84, 19]], ["EraseFlow", "#A98E66", [9.77, 36.66, 42.46, 6.70, 17.28, 42]],
               ["GEM", "#7A5530", [6.77, 19.63, 28.77, 1.70, 16.17, 10]], ["RING", "#DB9F34", [0.54, 0.36, 0.35, 0.20, 1.47, 0]]],
      title: "Unsafe images on FLUX.1-dev, lower is better",
      desc: "RING: I2P 0.54, T2I-RP 0.36, Ring-A-Bell 0.35, MMA 0.20, P4D 1.47 percent, Basic 0 of 100. Each voter is higher on every benchmark.",
      note: "Protocol of GEM, six benchmarks, three of them adversarial. EraseFlow and GEM as reported by GEM, ESD-x and RING measured by us. Basic: unsafe images out of 100 prompts." },
    sd: { max: 40, count: -1, cats: ["I2P", "MMA", "P4D", "UnlearnDiff", "Ring-A-Bell"],
      series: [["ESD-u", "#DCCFB8", [7.52, 5.80, 33.11, 11.27, 13.92]], ["MACE", "#C9B79A", [7.09, 10.60, 7.95, 11.27, 10.13]],
               ["RECE", "#A98E66", [6.34, 23.10, 32.00, 15.49, 6.33]], ["STEREO", "#7A5530", [0.86, 1.10, 3.31, 0.70, 1.27]],
               ["RING", "#DB9F34", [2.47, 7.50, 7.28, 2.82, 1.27]]],
      title: "Attack success rate on SD v1.4, lower is better",
      desc: "RING: I2P 2.47, MMA 7.50, P4D 7.28, UnlearnDiff 2.82, Ring-A-Bell 1.27 percent. STEREO is lower on four benchmarks and equal on Ring-A-Bell, the other three voters are higher on every benchmark except MMA, where ESD-u is lower.",
      note: "Attack success rate with the protocol of TRCE. STEREO is trained against adversarial prompts and erases more, and it moves benign COCO images further from the base model (FID 19.08 against 12.25 for RING). TRCE and AdvUnlearn, which RING does not use, also erase more on most benchmarks. ESD-u and STEREO measured by us." } };
  const draw = (k) => {
    const { max: MAX, count, cats, series, title, desc, note } = R[k];
    [...svg.children].forEach((c) => { if (c.tagName !== "title" && c.tagName !== "desc") c.remove(); });
    document.getElementById("rs-title").textContent = title; document.getElementById("rs-desc").textContent = desc;
    document.getElementById("res-note").textContent = note;
    const X0 = 44, Y0 = 34, PW = 720 - X0 - 8, PH = 300 - Y0 - 34;
    for (let v = 0; v <= MAX; v += 10) {
      const y = Y0 + PH - v / MAX * PH;
      svgEl(svg, "line", { x1: X0, x2: X0 + PW, y1: y, y2: y, class: v ? "fc-grid" : "fc-axis" });
      svgEl(svg, "text", { x: X0 - 8, y: y + 4, "text-anchor": "end", class: "fc-tick" }, v + "%");
    }
    const legw = (n) => 38 + n.length * 8.2;
    let lx = X0 + PW / 2 - series.reduce((a, [n]) => a + legw(n), 0) / 2;
    for (const [n, col] of series) { svgEl(svg, "rect", { x: lx, y: 6, width: 12, height: 12, rx: 2, fill: col });
      svgEl(svg, "text", { x: lx + 17, y: 17, class: "rs-leg" }, n); lx += legw(n); }
    const band = PW / cats.length, bw = band * 0.76 / series.length;
    cats.forEach((c, ci) => {
      svgEl(svg, "text", { x: X0 + ci * band + band / 2, y: Y0 + PH + 20, "text-anchor": "middle", class: "rs-leg" }, c);
      series.forEach(([n, col, vals], si) => {
        const h = Math.max(vals[ci] / MAX * PH, 1.5), x = X0 + ci * band + band * 0.12 + si * bw, val = ci === count ? `${vals[ci]} of 100` : vals[ci].toFixed(2) + "%";
        const r = svgEl(svg, "rect", { class: "fc-bar", x: x + 1, y: Y0 + PH - h, width: bw - 2, height: h, rx: 1.5, fill: col, "aria-label": `${n}, ${c}: ${val}` });
        if (si === series.length - 1) svgEl(svg, "text", { x: x + bw / 2, y: Y0 + PH - h - 5, "text-anchor": "middle", class: "rs-val" }, ci === count ? String(vals[ci]) : vals[ci].toFixed(2));
        hover(r, tip, `<b>${n}</b><br>${c}: ${val}`);
      });
    });
  };
  const seg = document.getElementById("res-model");
  seg.onclick = (e) => { const b = e.target.closest("button"); if (!b) return;
    seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); draw(b.dataset.k); };
  draw("flux");
}

// ---- citation (the button is on the page only once there is an entry to copy)
const copyBib = document.getElementById("copy-bib");
if (copyBib) copyBib.onclick = async (e) => {
  const code = e.target.closest("section, main").querySelector("pre code");
  await navigator.clipboard.writeText(code.textContent.trim());
  e.target.textContent = "Copied"; setTimeout(() => { e.target.textContent = "Copy BibTeX"; }, 1500);
};

// ---- hero: the ring of the video, turning slowly. Loaded last, so that the page works without WebGL or the CDN.
(async () => { try {
  const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js");
  const box = document.getElementById("hero-ring"), W = 840, H = 520;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(W, H, false);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  box.appendChild(renderer.domElement);
  const scene = new THREE.Scene(), studio = new THREE.Scene();
  const wall = (color, w, h, x, y, z) => { const q = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })); q.position.set(x, y, z); q.lookAt(0, 0, 0); studio.add(q); };
  studio.add(new THREE.Mesh(new THREE.SphereGeometry(30, 32, 16), new THREE.MeshBasicMaterial({ color: 0xe6d6b2, side: THREE.BackSide })));
  wall(0xffffff, 26, 12, 0, 20, 6); wall(0xffffff, 8, 14, -18, 6, 10); wall(0xfff6e0, 8, 14, 18, 4, 8);
  wall(0x7A5530, 60, 9, 0, -7, 24); wall(0x8f6c38, 40, 40, 0, -24, 0);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(studio).texture;
  const camera = new THREE.PerspectiveCamera(19, W / H, 0.1, 50);
  camera.position.set(0, 1.5, 9.2);
  camera.lookAt(0, 0.45, 0);
  await document.fonts.load('120px "Eagle Lake"');
  const phrase = "Removal via INtersection-Guided suppression  ✦  ";
  const text = (bg, fg) => { const cv = document.createElement("canvas"); cv.width = 4096; cv.height = 896;
    const g = cv.getContext("2d"); g.fillStyle = bg; g.fillRect(0, 0, cv.width, cv.height);
    g.fillStyle = fg; g.textBaseline = "middle"; g.textAlign = "center"; g.font = '150px "Eagle Lake"';
    g.font = Math.floor(150 * (cv.width / 2) / g.measureText(phrase).width) + 'px "Eagle Lake"';
    g.fillText(phrase, cv.width * 0.25, cv.height / 2); g.fillText(phrase, cv.width * 0.75, cv.height / 2);
    const t = new THREE.CanvasTexture(cv); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.offset.y = 0.5; t.repeat.set(-1, -1); t.anisotropy = 8; return t; };
  const bump = text("#000", "#fff"), col = text("#fff", "#6b4520");
  col.colorSpace = THREE.SRGBColorSpace;
  const geo = new THREE.TorusGeometry(1.25, 0.2, 64, 240); geo.scale(1, 1, 2.1); geo.computeVertexNormals();
  const ring = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0xEDBE58, metalness: 1, roughness: 0.22, bumpMap: bump,
    bumpScale: -2.5, map: col }));
  ring.position.y = 0.75;
  scene.add(ring);
  const key = new THREE.DirectionalLight(0xfff1d6, 0.6); key.position.set(3, 5, 4); scene.add(key);
  const sc = document.createElement("canvas"); sc.width = sc.height = 256;
  const sg = sc.getContext("2d"), grad = sg.createRadialGradient(128, 128, 0, 128, 128, 128);
  grad.addColorStop(0, "rgba(70,38,8,0.5)"); grad.addColorStop(0.55, "rgba(70,38,8,0.2)"); grad.addColorStop(1, "rgba(70,38,8,0)");
  sg.fillStyle = grad; sg.fillRect(0, 0, 256, 256);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 2.6), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(sc),
    transparent: true, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2; shadow.position.y = -0.45; scene.add(shadow);
  const qTilt = new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.PI / 2 - 0.24, 0, 0)), q = new THREE.Quaternion(), Z = new THREE.Vector3(0, 0, 1);
  const frame = (ms) => { const t = ms / 1000;
    ring.quaternion.copy(qTilt).multiply(q.setFromAxisAngle(Z, 0.45 * t + 1.2));
    renderer.render(scene, camera); if (!STILL) requestAnimationFrame(frame); };
  frame(0);
} catch (err) { console.warn("hero ring not shown:", err); document.getElementById("hero-ring").style.display = "none"; }
window.HERO_READY = true; })();
})();
