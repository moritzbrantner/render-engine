// render-engine oracle report. Everything on the page comes from the oracle's own output:
//   oracle/report.json  the CI run on lavapipe that built this site (FLIP gate, images)
//   gpu/report.json     the latest committed local run on the RTX 3060 Ti (GPU-time gate)
//   build.json          commit and workflow run that produced the site
const REPO = 'https://github.com/moritzbrantner/render-engine';

const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const fmt = v => (v == null ? '–' : v === 0 ? '0' : v < 0.001 ? v.toExponential(1) : v.toFixed(4));
const ms = v => (v == null ? '–' : `${v.toFixed(3)} ms`);
const g = v => +v.toPrecision(3);

async function json(path) {
  try {
    const r = await fetch(path, { cache: 'no-cache' });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

export async function load() {
  const [ci, gpu, build] = await Promise.all([json('oracle/report.json'), json('gpu/report.json'), json('build.json')]);
  return { ci, gpu, build };
}

// Theme: follows the system until the visitor picks one; the pick is remembered per browser.
export function theme() {
  const root = document.documentElement;
  const button = document.querySelector('.theme');
  let saved = null;
  try { saved = localStorage.getItem('theme'); } catch {}
  if (saved) root.dataset.theme = saved;
  const current = () => root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  const label = () => { button.textContent = current() === 'dark' ? 'Light theme' : 'Dark theme'; };
  label();
  button.addEventListener('click', () => {
    root.dataset.theme = current() === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch {}
    label();
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', label);
}

const prLinks = f => f.prs.map(n => `<a href="${REPO}/pull/${n}">PR #${n}</a>`).join('');
const decisionLink = f => `<a href="${REPO}/blob/main/docs/technical-decisions.md#${esc(f.decision)}">Decision record</a>`;
const featureOf = (report, s) => report.features.find(f => f.id === s.feature) || { id: s.feature, label: s.feature, prs: [], decision: '' };

// A FLIP value on a log scale from a thousandth of the gate to twice the gate; the tick is the
// gate. Passing scenarios sit far below it, so a linear scale would show them all as empty.
function scale(label, value, max) {
  const lo = Math.log10(max / 1000);
  const hi = Math.log10(max * 2);
  const at = v => Math.max(0, Math.min(1, (Math.log10(Math.max(v, 1e-12)) - lo) / (hi - lo))) * 100;
  const w = at(value);
  return `<div class="scale"><span class="k">${label}</span>
    <span class="track" title="${label} ${value}; gate ${max} (log scale)"><span class="fill" style="width:${w}%;--full:${w > 0 ? (100 / w) * 100 : 100}%"></span><span class="gate-tick" style="left:${at(max)}%"></span></span>
    <span class="v">${fmt(value)}</span></div>`;
}

function ratioBar(e, b, margin) {
  if (e == null || b == null) return '–';
  const r = e / b;
  const max = Math.max(1.5, margin * 1.25);
  return `<div class="ratiobar ${r > margin ? 'slow' : ''}"><span class="track"><span class="fill" style="width:${Math.min(1, r / max) * 100}%"></span><span class="gate-tick" style="left:${(margin / max) * 100}%"></span></span><span>${r.toFixed(2)}×</span></div>`;
}

const status = s => `<span class="status ${s.passed ? 'pass' : 'fail'}">${s.passed ? 'Pass' : 'Fail'}</span>`;

// The three.js side (D8): passed, failed or a gap of the WebGL 2 tier (with its issue).
const THREE_LABEL = { passed: 'Pass', failed: 'Fail', gap: 'Tier gap' };
const issueLink = n => (n ? ` <a href="${REPO}/issues/${n}">#${n}</a>` : '');
const threeStatus = t => (t
  ? `<span class="status ${t.status === 'passed' ? 'pass' : t.status === 'failed' ? 'fail' : 'gap'}">${THREE_LABEL[t.status] ?? esc(t.status)}</span>`
  : '<span class="status gap">Not run</span>');
const hasThreeImage = t => t && (t.status === 'passed' || t.flip_mean != null);
const threeNote = t => (t.status === 'gap' ? t.reason : t.status === 'passed' ? '' : t.flip_mean != null ? 'image differs' : t.result ?? '');

function threeTable(ci) {
  const rows = ci.scenarios.filter(s => s.three);
  if (!rows.length) return '<p class="empty">This report has no three.js side (the oracle ran with <code>--no-three</code>).</p>';
  return `<div class="table-wrap"><table>
    <thead><tr><th>Scenario</th><th>three.js vs Bevy</th><th>FLIP mean</th><th>FLIP p99</th><th>render-engine vs Bevy</th><th>Note</th></tr></thead>
    <tbody>${rows.map(s => `<tr><td><a href="scenario.html?s=${encodeURIComponent(s.scenario)}">${esc(s.scenario)}</a></td>
      <td>${threeStatus(s.three)}</td><td class="num">${fmt(s.three.flip_mean)}</td><td class="num">${fmt(s.three.flip_p99)}</td><td>${status(s)}</td>
      <td>${s.three.status === 'passed' ? '' : esc(threeNote(s.three))}${issueLink(s.three.issue)}</td></tr>`).join('')}</tbody>
  </table></div>`;
}

function gpuTable(gpu, names) {
  if (!gpu) return '<p class="empty">No local GPU run is committed yet. Run <code>bash scripts/record-local-gpu.sh</code> on the RTX 3060 Ti and commit <code>docs/oracle-local-gpu.json</code>.</p>';
  const rows = gpu.scenarios.filter(s => !names || names.includes(s.scenario));
  return `<div class="table-wrap"><table>
    <thead><tr><th>Scenario</th><th>vs Bevy</th><th>Result</th><th>render-engine</th><th>Bevy</th></tr></thead>
    <tbody>${rows.map(s => `<tr><td><a href="scenario.html?s=${encodeURIComponent(s.scenario)}">${esc(s.scenario)}</a></td>
      <td class="ratio">${ratioBar(s.engine_gpu_ms, s.bevy_gpu_ms, gpu.gpu_margin)}</td><td>${status(s)}</td><td>${ms(s.engine_gpu_ms)}</td><td>${ms(s.bevy_gpu_ms)}</td></tr>`).join('')}</tbody>
  </table></div>`;
}

// Alive particles per frame, one line per emitter, as an inline SVG chart.
function aliveChart(s) {
  const pops = s.population || [];
  const frames = Math.max(1, ...pops.map(p => p.alive.length));
  const top = Math.max(1, ...pops.flatMap(p => p.alive));
  const W = 320, H = 96, pad = 4;
  const x = i => pad + (i / Math.max(1, frames - 1)) * (W - 2 * pad);
  const y = v => H - pad - (v / top) * (H - 2 * pad);
  const lines = pops.map((p, k) => `<polyline class="series s${k % 2}" points="${p.alive.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')}"/>`).join('');
  const marks = (s.captures || []).map(c => `<line class="mark" x1="${x(c.frame - 1).toFixed(1)}" x2="${x(c.frame - 1).toFixed(1)}" y1="${pad}" y2="${H - pad}"/>`).join('');
  const legend = pops.map((p, k) => `<span class="key s${k % 2}">${esc(p.emitter)}: ${p.alive.length ? p.alive[p.alive.length - 1] : 0} alive at the end, lifetime ${p.lifetime.toFixed(3)} s</span>`).join('');
  return `<figure class="alive"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Alive particles per frame">${marks}${lines}</svg>
    <figcaption>Alive particles per frame (peak ${top}); vertical lines mark the captures. ${legend}</figcaption></figure>`;
}

// A particle capture's three.js result, when the three.js side ran it.
function threeCapture(s, c) {
  const t = s.three?.captures?.find(x => x.label === c.label);
  if (!t) return '';
  const gate = t.tier === 'exact' ? `FLIP mean ${fmt(t.flip_mean)}, p99 ${fmt(t.flip_p99)}` : `coverage ${fmt(t.stats.coverage)}, spatial ${fmt(t.stats.spatial)}, colour ${fmt(t.stats.colour)}`;
  return ` · <a href="oracle/${esc(s.scenario)}.${esc(c.label)}.three.png">three.js</a> ${gate} ${status(t)}`;
}

function particleSection(ci) {
  const list = ci.particles || [];
  if (!list.length) return '';
  const gate = c => c.tier === 'exact'
    ? `FLIP mean ${fmt(c.flip_mean)}, p99 ${fmt(c.flip_p99)}`
    : `coverage ${fmt(c.stats.coverage)}, spatial ${fmt(c.stats.spatial)}, colour ${fmt(c.stats.colour)}`;
  return `<section class="section" id="particles">
    <h2>Particles</h2>
    <p>Bevy with <code>bevy_hanabi</code> against render-engine's emitters, both at a fixed 1/64 s timestep and a fixed seed. A capture taken before any particle dies needs an exact image match (the FLIP gate above). Later captures are compared by coverage, spatial and colour statistics. The spawn and alive counts have to match on every frame. The images are render-engine's; hover for the FLIP heat map. The three.js side (<code>packages/three-lighting/particles.js</code>, the WebGL 2 fallback) runs the same emitters under the same gates. <a href="${REPO}/blob/main/docs/technical-decisions.md#d9--particle-parity-seeded-replay-then-statistics">Decision record</a>.</p>
    ${list.map(s => `<div class="particle">
      <header><h3>${esc(s.scenario)}</h3>${status(s)}</header>
      <p class="cap">${esc(s.capability)} · seed ${s.seed} · statistics gate: coverage ≤ ${g(s.stat_max.coverage)}, spatial ≤ ${g(s.stat_max.spatial)}, colour ≤ ${g(s.stat_max.colour)} · spawn and alive counts ${s.population_passed ? 'match' : 'differ'} · three.js ${threeStatus(s.three)}${s.three && s.three.status !== 'passed' ? ` ${esc(threeNote(s.three))}${issueLink(s.three.issue)}` : ''}</p>
      <div class="grid">${s.captures.map(c => `<figure class="card" tabindex="0">
        <div class="thumb"><img loading="lazy" src="oracle/${esc(s.scenario)}.${esc(c.label)}.engine.png" alt="${esc(s.scenario)} at ${c.time} s, render-engine"><img class="heat" loading="lazy" src="oracle/${esc(s.scenario)}.${esc(c.label)}.flip.png" alt=""></div>
        <figcaption class="body"><div class="row"><h3>t = ${c.time.toFixed(2)} s</h3><span class="tier">${esc(c.tier)}</span>${status(c)}</div>
        <p class="cap">${gate(c)} · ${c.alive} alive · frame ${c.frame} · <a href="oracle/${esc(s.scenario)}.${esc(c.label)}.bevy.png">Bevy image</a>${threeCapture(s, c)}</p></figcaption>
      </figure>`).join('')}</div>
      ${aliveChart(s)}
    </div>`).join('')}
  </section>`;
}

function runInfo(build, gpu) {
  const parts = [];
  if (build?.sha) parts.push(`Built from <a href="${REPO}/commit/${esc(build.sha)}">${esc(build.sha.slice(0, 7))}</a>${build.date ? ` on ${esc(build.date)}` : ''}${build.run_url ? ` by <a href="${esc(build.run_url)}">this CI run</a>` : ''}.`);
  if (gpu) parts.push(`Local GPU numbers: ${esc(gpu.adapter)}${gpu.commit ? `, commit <a href="${REPO}/commit/${esc(gpu.commit)}">${esc(gpu.commit.slice(0, 7))}</a>` : ''}${gpu.date ? `, ${esc(gpu.date)}` : ''}.`);
  return parts.join(' ');
}

export function renderIndex({ ci, gpu, build }) {
  const main = document.querySelector('main');
  if (!ci) {
    main.innerHTML = '<div class="wrap"><p class="empty">No oracle report yet. Run the oracle (<code>cargo run --release --manifest-path oracle/Cargo.toml</code>), then <code>bash scripts/build-pages.sh</code>.</p></div>';
    return;
  }
  const total = ci.scenarios.length;
  const passed = ci.scenarios.filter(s => s.passed).length;
  const worstMean = Math.max(...ci.scenarios.map(s => s.flip_mean));
  const worstP99 = Math.max(...ci.scenarios.map(s => s.flip_p99));
  const gpuPassed = gpu ? gpu.scenarios.filter(s => s.passed).length : null;
  const worstRatio = gpu ? Math.max(...gpu.scenarios.filter(s => s.engine_gpu_ms && s.bevy_gpu_ms).map(s => s.engine_gpu_ms / s.bevy_gpu_ms)) : null;
  const features = ci.features.filter(f => ci.scenarios.some(s => s.feature === f.id));
  const web = ci.scenarios.filter(s => s.three);
  const webPassed = web.filter(s => s.three.status === 'passed').length;
  const webGaps = web.filter(s => s.three.status === 'gap').length;

  main.innerHTML = `
  <section class="hero"><div class="wrap">
    <h1 class="verdict ${passed < total ? 'failing' : ''}">${passed} <span class="of">of ${total} scenarios match Bevy</span></h1>
    <p class="lede">Every scenario is rendered headless by Bevy, the reference renderer, and by render-engine, then compared with NVIDIA FLIP, a perceptual image difference. Hover a scenario to see its FLIP heat map, or open it to compare the images side by side, by swiping or by toggling.</p>
    <div class="gates">
      <div class="gate"><h2>Image gate, CI on lavapipe</h2><p>Mean FLIP ≤ ${g(ci.flip_mean_max)}, 99th percentile ≤ ${g(ci.flip_p99_max)}</p><p>Worst: <span class="num">${fmt(worstMean)}</span> mean, <span class="num">${fmt(worstP99)}</span> p99</p></div>
      <div class="gate"><h2>GPU-time gate, local RTX 3060 Ti</h2><p>render-engine ≤ ${(gpu?.gpu_margin ?? ci.gpu_margin).toFixed(2)}× Bevy's median frame time</p>${gpu ? `<p>Slowest: <span class="num">${worstRatio.toFixed(2)}×</span>, ${gpuPassed} of ${gpu.scenarios.length} pass</p>` : '<p>No local run committed.</p>'}</div>
      <div class="gate"><h2>Web gate, three.js on CI</h2><p>The same FLIP gate against Bevy, rendered in headless Chromium on the same software Vulkan (lavapipe)</p>${web.length ? `<p><span class="num">${webPassed}</span> of ${web.length} lighting scenarios pass${webGaps ? `, ${webGaps} are gaps of the reduced WebGL 2 tier` : ', every one ported'}. <a href="#web">Table</a></p>` : '<p>Not run.</p>'}</div>
    </div>
  </div></section>
  <div class="wrap">
    <div class="filters" role="group" aria-label="Filter by feature">
      <button class="chip" data-f="" aria-pressed="true">All<span>${total}</span></button>
      ${features.map(f => `<button class="chip" data-f="${esc(f.id)}" aria-pressed="false">${esc(f.label)}<span>${ci.scenarios.filter(s => s.feature === f.id).length}</span></button>`).join('')}
    </div>
    ${features.map(f => `<section class="group" data-f="${esc(f.id)}">
      <header><h2>${esc(f.label)}</h2><span class="links">${prLinks(f)}${decisionLink(f)}</span></header>
      <div class="grid">${ci.scenarios.filter(s => s.feature === f.id).map(s => `
        <a class="card" href="scenario.html?s=${encodeURIComponent(s.scenario)}">
          <div class="thumb"><img loading="lazy" src="oracle/${esc(s.scenario)}.engine.png" alt="${esc(s.scenario)}, render-engine"><img class="heat" loading="lazy" src="oracle/${esc(s.scenario)}.flip.png" alt=""></div>
          <div class="body">
            <div class="row"><h3>${esc(s.scenario)}</h3>${status(s)}</div>
            <p class="cap">${esc(s.capability)}</p>
            ${scale('Mean', s.flip_mean, g(ci.flip_mean_max))}
            ${scale('p99', s.flip_p99, g(ci.flip_p99_max))}
            ${s.three ? `<div class="row web"><span class="k">three.js</span>${threeStatus(s.three)}<span class="v">${fmt(s.three.flip_mean)}</span></div>` : ''}
          </div>
        </a>`).join('')}</div>
    </section>`).join('')}
    <section class="section" id="web">
      <h2>Web: three.js</h2>
      <p>Each lighting scenario rendered in headless Chromium (WebGL 2 through ANGLE on Vulkan; on CI the same lavapipe device as Bevy) through <code>packages/three-lighting</code>, the three.js port the mmorpg web client uses, and compared with Bevy under the same FLIP gate as render-engine. A scenario counts as done on the web only when this side passes. WebGL 2 is the reduced browser tier: a scenario it does not draw is a tier gap, linked to its feature's issue (<a href="${REPO}/blob/main/docs/webgl2-fallback.md#the-webgl-2-tier">tier list</a>). <a href="${REPO}/blob/main/docs/technical-decisions.md#d8--web-path-a-threejs-port-gated-by-the-same-oracle">Decision record</a>.</p>
      ${threeTable(ci)}
    </section>
    ${particleSection(ci)}
    <section class="section" id="gpu-time">
      <h2>GPU time</h2>
      <p>GPU frame time (the sum of the frame's pass spans, on both sides): the median over ${gpu?.frames ?? 200} frames of each side's fastest timing round, rounds alternating between Bevy and render-engine; the gate is ${(gpu?.gpu_margin ?? ci.gpu_margin).toFixed(2)}× Bevy, marked on each bar. Measured locally on ${esc(gpu?.adapter ?? 'the RTX 3060 Ti')}. CI has no GPU, so these numbers come from the latest committed local run, not from the CI run that built this page.</p>
      ${gpuTable(gpu)}
    </section>
    <footer>${runInfo(build, gpu)} <a href="${REPO}">Source</a>.</footer>
  </div>`;

  const chips = [...main.querySelectorAll('.chip')];
  const apply = id => {
    chips.forEach(c => c.setAttribute('aria-pressed', String(c.dataset.f === id)));
    main.querySelectorAll('.group').forEach(g => { g.hidden = id !== '' && g.dataset.f !== id; });
  };
  chips.forEach(c => c.addEventListener('click', () => {
    apply(c.dataset.f);
    history.replaceState(null, '', c.dataset.f ? `#${c.dataset.f}` : location.pathname);
  }));
  const initial = location.hash.slice(1);
  if (features.some(f => f.id === initial)) apply(initial);
  else if (initial) document.getElementById(initial)?.scrollIntoView();
}

export function renderScenario({ ci, gpu, build }) {
  const main = document.querySelector('main');
  const name = new URLSearchParams(location.search).get('s');
  const i = ci ? ci.scenarios.findIndex(s => s.scenario === name) : -1;
  if (i < 0) {
    main.innerHTML = `<div class="wrap"><p class="empty">${ci ? `No scenario named “${esc(name ?? '')}” in this report.` : 'No oracle report yet.'} <a href="./">Show all scenarios</a></p></div>`;
    return;
  }
  const s = ci.scenarios[i];
  const f = featureOf(ci, s);
  const local = gpu?.scenarios.find(g => g.scenario === s.scenario);
  const prev = ci.scenarios[(i - 1 + ci.scenarios.length) % ci.scenarios.length];
  const next = ci.scenarios[(i + 1) % ci.scenarios.length];
  const img = k => `oracle/${encodeURIComponent(s.scenario)}.${k}.png`;
  const withThree = hasThreeImage(s.three);
  document.title = `${s.scenario} · render-engine vs Bevy`;

  main.innerHTML = `<div class="wrap">
    <p class="crumbs"><a href="./">All scenarios</a> / <a href="./#${esc(f.id)}">${esc(f.label)}</a></p>
    <h1 class="title">${esc(s.scenario)}</h1>
    <p class="sub">${esc(s.capability)} · ${s.width}×${s.height} · ${prLinks(f).replace(/<\/a><a/g, '</a> · <a')} · ${decisionLink(f)}</p>
    <div class="facts">
      <div class="gate"><h2>FLIP on lavapipe (CI)</h2>${scale('Mean', s.flip_mean, g(ci.flip_mean_max))}${scale('p99', s.flip_p99, g(ci.flip_p99_max))}<p>${status(s)} gate: mean ≤ ${g(ci.flip_mean_max)}, p99 ≤ ${g(ci.flip_p99_max)}</p></div>
      <div class="gate"><h2>GPU time, local RTX 3060 Ti</h2>${local ? `<p>render-engine <span class="num">${ms(local.engine_gpu_ms)}</span></p><p>Bevy ${ms(local.bevy_gpu_ms)}</p>${ratioBar(local.engine_gpu_ms, local.bevy_gpu_ms, gpu.gpu_margin)}` : '<p>Not in the committed local run.</p>'}</div>
      <div class="gate"><h2>GPU time on lavapipe (advisory)</h2><p>render-engine ${ms(s.engine_gpu_ms)}</p><p>Bevy ${ms(s.bevy_gpu_ms)}</p><p>Software rendering; not gated.</p></div>
      <div class="gate"><h2>three.js vs Bevy, CI</h2>${withThree ? `${scale('Mean', s.three.flip_mean, g(ci.flip_mean_max))}${scale('p99', s.three.flip_p99, g(ci.flip_p99_max))}` : ''}<p>${threeStatus(s.three)}${s.three && s.three.status !== 'passed' ? ` ${esc(threeNote(s.three))}${issueLink(s.three.issue)}` : ''}</p></div>
    </div>
    <div class="modes" role="group" aria-label="Comparison view">
      <button data-m="side" aria-pressed="true">Side by side</button>
      <button data-m="swipe" aria-pressed="false">Swipe</button>
      <button data-m="toggle" aria-pressed="false">Toggle</button>
    </div>
    <div id="view"></div>
    <nav class="pager"><a href="scenario.html?s=${encodeURIComponent(prev.scenario)}">Previous: ${esc(prev.scenario)}</a><a href="scenario.html?s=${encodeURIComponent(next.scenario)}">Next: ${esc(next.scenario)}</a></nav>
    <footer>${runInfo(build, gpu)}</footer>
  </div>`;

  const legend = `<div class="legend"><span>0, identical</span><span class="ramp"></span><span>1, maximally different</span></div>`;
  const view = main.querySelector('#view');
  const modes = {
    side: () => {
      view.innerHTML = `<div class="triple">
        <figure><img src="${img('engine')}" alt="render-engine"><figcaption>render-engine</figcaption></figure>
        <figure><img src="${img('bevy')}" alt="Bevy"><figcaption>Bevy (oracle)</figcaption></figure>
        ${withThree ? `<figure><img src="${img('three')}" alt="three.js"><figcaption>three.js (web)</figcaption></figure>` : ''}
        <figure><img src="${img('flip')}" alt="FLIP error map"><figcaption>FLIP error map, render-engine vs Bevy</figcaption>${legend}</figure>
        ${withThree ? `<figure><img src="${img('three.flip')}" alt="FLIP error map, three.js"><figcaption>FLIP error map, three.js vs Bevy</figcaption></figure>` : ''}
      </div>`;
    },
    swipe: () => {
      view.innerHTML = `<div class="stage" style="--x:50%">
        <img src="${img('bevy')}" alt="Bevy">
        <img class="top" src="${img('engine')}" alt="render-engine">
        <span class="handle"></span><span class="tag l">render-engine</span><span class="tag r">Bevy</span>
        <input type="range" min="0" max="100" step="0.1" value="50" aria-label="Swipe between render-engine and Bevy">
      </div><p class="hint">Drag across the image, or focus it and use the arrow keys.</p>`;
      const stage = view.querySelector('.stage');
      const range = stage.querySelector('input');
      range.addEventListener('input', () => stage.style.setProperty('--x', `${range.value}%`));
    },
    toggle: () => {
      const states = [['engine', 'render-engine'], ['bevy', 'Bevy (oracle)'], ['flip', 'FLIP error map']];
      if (withThree) states.push(['three', 'three.js (web)'], ['three.flip', 'FLIP error map, three.js']);
      let at = 0;
      view.innerHTML = `<div class="stage toggle" role="button" tabindex="0" aria-label="Show the next image">
        <img src="${img('engine')}" alt=""><span class="tag l"></span>
      </div><p class="hint">Click, tap or press Space to cycle render-engine, Bevy, the FLIP map${withThree ? ' and the three.js side' : ''}.</p>${legend}`;
      const stage = view.querySelector('.stage');
      const image = stage.querySelector('img');
      const tag = stage.querySelector('.tag');
      states.forEach(([k]) => { new Image().src = img(k); });
      const show = n => { at = n; image.src = img(states[at][0]); image.alt = states[at][1]; tag.textContent = states[at][1]; };
      show(0);
      stage.addEventListener('click', () => show((at + 1) % states.length));
      stage.addEventListener('keydown', e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); show((at + 1) % states.length); } });
    },
  };
  const buttons = [...main.querySelectorAll('.modes button')];
  const pick = m => {
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.m === m)));
    modes[m]();
    try { localStorage.setItem('compare', m); } catch {}
  };
  buttons.forEach(b => b.addEventListener('click', () => pick(b.dataset.m)));
  let saved = 'side';
  try { saved = localStorage.getItem('compare') || 'side'; } catch {}
  pick(modes[saved] ? saved : 'side');
}

// ---------------------------------------------------------------------------------------------
// Procedural material benchmark (#213): materials/report.json, recorded by
// scripts/material-bench.sh (docs/material-bench.json) against materials/schema.json. Its
// stable URLs are what asset-tooling's Material Studio links to and reads.

export async function loadMaterials() {
  const [report, build, shots, ci] = await Promise.all([json('materials/report.json'), json('build.json'), json('materials/showcase/showcase.json'), json('oracle/report.json')]);
  return { report, build, shots, ci };
}

const mib = b => (b == null ? '–' : `${(b / 2 ** 20).toFixed(1)} MiB`);
const runLabel = r => `${r.browser ? esc(r.browser.split(' ')[0]) + ' ' : ''}${esc(r.platform)}${r.fallback ? ' (fallback)' : ''}`;
const lit = x => x?.gpu_pass_ms?.['lit opaque'];

function combos(report) {
  const out = [];
  for (const v of report.kit.variants.map(v => v.variant)) for (const e of report.encodings.map(e => e.id)) out.push([v, e]);
  return out;
}

// GPU generation against prebuilt KTX2 (#214, scripts/material-gpu-gen.sh): the report's
// `gpu_generation` section, with its decision first.
function db(diff) {
  if (diff == null) return '–';
  const rgb = diff.psnr_db == null ? 'RGB identical' : `${esc(diff.psnr_db)} dB<br><span class="cap">${(diff.differing * 100).toPrecision(2)} % differ, max ${esc(diff.max_abs)}</span>`;
  return diff.alpha_max_abs == null ? rgb : `${rgb}<br><span class="cap">alpha max ${esc(diff.alpha_max_abs)}</span>`;
}

function gpuGeneration(g) {
  const cases = g.runs[0]?.results.map(r => [r.material, r.size]) ?? [];
  const native = g.runs.find(r => r.platform === 'native' && !r.fallback);
  const result = (run, m, s) => run.results.find(r => r.material === m && r.size === s);
  const cpu = (m, s) => g.cpu.results.find(r => r.material === m && r.size === s);
  const short = m => esc(m.replace('procedural.', ''));
  return `<section class="section" id="gpu-generation">
      <h2>GPU generation against prebuilt KTX2 (#214)</h2>
      <p><strong>${esc(g.decision.verdict)}</strong>: ${esc(g.decision.summary)}</p>
      <ul>${g.decision.reasons.map(r => `<li>${esc(r)}</li>`).join('')}</ul>
      <p>asset-tooling's ${esc(g.port.family)} generator (version ${esc(g.cpu.generator.version)}) ported to WGSL (<a href="${REPO}/blob/main/${esc(g.port.shader)}">${esc(g.port.shader)}</a>, ${g.port.wgsl_lines} lines; WebGL 2: ${esc(g.port.webgl2)}), against the same generator in ${esc(g.cpu.runtime)}. Recorded ${esc(g.date)} at <a href="${REPO}/commit/${esc(g.commit)}">${esc(g.commit.slice(0, 7))}</a>.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Material</th><th>CPU (Bun)</th>${g.runs.map(r => `<th>${runLabel(r)}<br>GPU / cold${r.timing_contaminated ? '<br><span class="cap">shared GPU</span>' : ''}</th>`).join('')}${native ? '<th>KTX2 download / transcode RGBA8 / BC7</th>' : ''}</tr></thead>
        <tbody>${cases.map(([m, s]) => { const n = native && result(native, m, s); return `<tr><td>${short(m)} ${s}</td><td>${ms(cpu(m, s)?.warm_ms)}</td>
          ${g.runs.map(r => { const x = result(r, m, s); return `<td>${x ? `${ms(x.generated.gpu_ms)}<br><span class="cap">cold ${ms(x.generated.cold_ms)}</span>` : '–'}</td>`; }).join('')}
          ${native ? `<td>${n ? `${mib(n.ktx2.download_bytes)}<br><span class="cap">${ms(n.ktx2.transcode_rgba8_ms)} / ${ms(n.ktx2.transcode_bc7_ms)}</span>` : '–'}</td>` : ''}</tr>`; }).join('')}</tbody>
      </table></div>
      <p>Level 0 against asset-tooling's CPU texels (RGB PSNR and maximum alpha difference in 8-bit steps where recorded), generated on each backend and, natively, the shipped KTX2 maps transcoded.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Material</th><th>Map</th>${g.runs.map(r => `<th>${runLabel(r)}</th>`).join('')}${native ? '<th>KTX2</th>' : ''}</tr></thead>
        <tbody>${cases.flatMap(([m, s]) => ['baseColor', 'normal', 'orm'].map(map => `<tr><td>${short(m)} ${s}</td><td>${map}</td>
          ${g.runs.map(r => `<td>${db(result(r, m, s)?.equivalence[map]?.generated)}</td>`).join('')}
          ${native ? `<td>${db(result(native, m, s)?.equivalence[map]?.ktx2)}</td>` : ''}</tr>`)).join('')}</tbody>
      </table></div>
      ${native ? `<p>Natively: the swatch drawn with each set of maps, and the same function evaluated per pixel instead of baked (${native.results[0].per_pixel.width}×${native.results[0].per_pixel.height}, ${native.results[0].per_pixel.evaluations_per_pixel} evaluations a pixel for the normal).</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Material</th><th>Lit opaque, KTX2 / generated</th><th>Frame difference</th><th>Per-pixel evaluation</th><th>Resident RGBA8 / BC7</th></tr></thead>
        <tbody>${native.results.map(r => `<tr><td>${short(r.material)} ${r.size}</td><td>${ms(r.frame.ktx2_rgba8?.lit_opaque_ms)} / ${ms(r.frame.generated?.lit_opaque_ms)}</td><td>${db(r.frame.difference)}</td><td>${ms(r.per_pixel.gpu_ms)}</td><td>${mib(r.ktx2.resident_rgba8_bytes)} / ${mib(r.ktx2.resident_bc7_bytes)}</td></tr>`).join('')}</tbody>
      </table></div>` : ''}
      <p>Identical texels across backends (FNV-1a of level 0): ${cases.map(([m, s]) => { const groups = new Set(g.runs.map(r => ['baseColor', 'normal', 'orm'].map(map => result(r, m, s)?.generated.fnv1a64[map]).join())); return `${short(m)} ${s}: ${groups.size === 1 ? 'all equal' : `${groups.size} distinct outputs`}`; }).join('; ')}.</p>
      <h3>Revisit when</h3>
      <ul>${g.decision.revisit_when.map(r => `<li>${esc(r)}</li>`).join('')}</ul>
      <h3>Limitations</h3>
      <ul>${g.limitations.map(l => `<li>${esc(l)}</li>`).join('')}</ul>
      ${g.unmeasured.length ? `<p>Not measured: ${g.unmeasured.map(u => `${esc(u.id)} (${esc(u.reason)})`).join('; ')}.</p>` : ''}
    </section>`;
}

// The showcase (#210): materials/showcase/showcase.json and its JPEG shots
// (scripts/material-showcase.sh, docs/material-showcase/), visual quality only; beside it the
// renderer's correctness on the same board, the oracle's procedural_materials scenarios against
// Bevy from this site's own CI run.
function showcase(shots, ci) {
  const parity = ci?.scenarios.filter(s => s.scenario.startsWith('procedural_materials')) ?? [];
  return `${shots ? `<section class="section" id="showcase">
      <h2>Showcase: visual quality</h2>
      <p>The kit's ${shots.materials.length} materials at full resolution on a material board (each on a slab with a ball, stone, wood and cloth from the left, at the kit's physical scale) under fixed lights, drawn by render-engine natively (${esc(shots.adapter)}; kit tar <code>${esc(shots.kit.tar_sha256.slice(0, 12))}</code>). How the materials look, not a gate.</p>
      <div class="grid">${shots.shots.map(s => `<figure class="card"><a class="thumb" href="materials/showcase/${esc(s.image)}"><img loading="lazy" src="materials/showcase/${esc(s.image)}" alt="${esc(s.title)}"></a>
        <figcaption class="body"><h3>${esc(s.id)}</h3><p class="cap">${esc(s.title)}</p></figcaption></figure>`).join('')}</div>
    </section>` : ''}
    <section class="section" id="parity">
      <h2>Renderer correctness: Bevy parity</h2>
      <p>The same board with the kit's maps at 256 px (<code>assets/materials/</code>), rendered by render-engine and by Bevy in this site's oracle run and judged by the image gate, like every <a href="./">lighting scenario</a>. A pass says render-engine draws these materials as Bevy does; it says nothing about how good they look.</p>
      ${parity.length ? `<div class="table-wrap"><table>
        <thead><tr><th>Scenario</th><th>vs Bevy</th><th>FLIP mean</th><th>FLIP p99</th><th>three.js</th></tr></thead>
        <tbody>${parity.map(s => `<tr><td><a href="scenario.html?s=${encodeURIComponent(s.scenario)}">${esc(s.scenario)}</a></td><td>${status(s)}</td><td class="num">${fmt(s.flip_mean)}</td><td class="num">${fmt(s.flip_p99)}</td><td>${threeStatus(s.three)}</td></tr>`).join('')}</tbody>
      </table></div>` : '<p class="empty">This site has no oracle run with the procedural_materials scenarios.</p>'}
    </section>`;
}

export function renderMaterials({ report, build, shots, ci }) {
  const main = document.querySelector('main');
  if (!report) {
    main.innerHTML = '<div class="wrap"><p class="empty">No material benchmark is recorded yet. Run <code>bash scripts/material-bench.sh</code> on a GPU machine and commit <code>docs/material-bench.json</code>.</p></div>';
    return;
  }
  const runs = report.runs;
  const find = (r, v, e, w, m = null) => r.results.find(x => x.variant === v && x.encoding === e && x.workload === w && x.material === m);
  const measured = (v, e) => runs.some(r => r.results.some(x => x.variant === v && x.encoding === e));
  const native = runs.find(r => r.platform === 'native' && !r.fallback);
  const grid = (v, e) => runs.map(r => find(r, v, e, 'grid')).find(Boolean);
  const transcode = (r, v, e) => r.transcodes.find(t => t.variant === v && t.encoding === e);
  const ktx2 = (v) => {
    const t = native && transcode(native, v, 'rgba8');
    return t?.maps ? t.maps.reduce((n, m) => n + m.ktx2_bytes, 0) : null;
  };
  const cell = (x) => (x ? `${ms(x.gpu_ms)}${lit(x) != null ? `<br><span class="cap">lit ${ms(lit(x))}</span>` : ''}` : '–');

  main.innerHTML = `
  <section class="hero"><div class="wrap">
    <h1 class="verdict">Procedural materials <span class="of">on ${runs.length} backends</span></h1>
    <p class="lede">asset-tooling's pinned <code>${esc(report.kit.release)}</code> kit (${report.kit.materials.length} materials, ${report.kit.variants.length} variants; tar <code>${esc(report.kit.tar_sha256.slice(0, 12))}</code>) transcoded, uploaded and drawn by render-engine natively and on WebGPU, and by three-lighting on WebGL 2. Evidence for choosing a texture budget, not a gate. Machine-readable: <a href="materials/report.json">report.json</a> against <a href="materials/schema.json">schema.json</a>.</p>
  </div></section>
  <div class="wrap">
    ${showcase(shots, ci)}
    <section class="section" id="runs">
      <h2>Backends</h2>
      <p>${esc(report.protocol.statistic)}; ${report.protocol.frames} frames at ${report.protocol.width}×${report.protocol.height} after ${report.protocol.warmup_ms} ms of warm-up. GPU time: ${esc(report.protocol.gpu_time)}. Recorded ${esc(report.date)} at <a href="${REPO}/commit/${esc(report.commit)}">${esc(report.commit.slice(0, 7))}</a>.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Run</th><th>Adapter</th><th>Backend</th><th>GPU timestamps</th><th>Combinations</th><th>Load before</th></tr></thead>
        <tbody>${runs.map(r => `<tr><td>${runLabel(r)}</td><td>${esc(r.adapter || '–')}</td><td>${esc(r.backend)}</td><td>${r.timestamps ? 'yes' : 'no'}</td>
          <td>${new Set(r.results.map(x => `${x.variant}/${x.encoding}`)).size} measured${r.skipped.length ? `, ${r.skipped.length} not` : ''}</td><td>${esc(r.load_before)}</td></tr>`).join('')}
        ${report.unmeasured.map(u => `<tr><td>${esc(u.id)}</td><td colspan="5">Not measured: ${esc(u.reason)}</td></tr>`).join('')}</tbody>
      </table></div>
    </section>
    <section class="section" id="residency">
      <h2>Residency and loading</h2>
      <p>Texture memory of all ${report.kit.materials.length} materials as uploaded (mip chains), the KTX2 download, and per run the time to transcode (basisu) and upload the maps.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Variant</th><th>Encoding</th><th>GPU texture memory</th><th>KTX2 files</th>${runs.map(r => `<th>${runLabel(r)}<br>transcode / upload</th>`).join('')}</tr></thead>
        <tbody>${combos(report).filter(([v, e]) => measured(v, e)).map(([v, e]) => `<tr><td>${esc(v)}</td><td>${esc(e)}</td><td>${mib(grid(v, e)?.texture_bytes)}</td><td>${mib(ktx2(v))}</td>
          ${runs.map(r => { const t = transcode(r, v, e); return `<td>${t ? `${ms(t.transcode_ms)} / ${ms(t.upload_ms)}` : '–'}</td>`; }).join('')}</tr>`).join('')}</tbody>
      </table></div>
    </section>
    ${report.workloads.filter(w => w.id !== 'swatch').map(w => `<section class="section" id="${esc(w.id)}">
      <h2>GPU time: ${esc(w.id)}</h2>
      <p>${esc(w.description)}. Frame GPU time, and the lit opaque pass where the backend times passes.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Variant</th><th>Encoding</th>${runs.map(r => `<th>${runLabel(r)}</th>`).join('')}</tr></thead>
        <tbody>${combos(report).filter(([v, e]) => measured(v, e)).map(([v, e]) => `<tr><td>${esc(v)}</td><td>${esc(e)}</td>${runs.map(r => `<td>${cell(find(r, v, e, w.id))}</td>`).join('')}</tr>`).join('')}</tbody>
      </table></div>
    </section>`).join('')}
    ${native ? `<section class="section" id="swatch">
      <h2>Per material: ${esc(native.adapter)}</h2>
      <p>${esc(report.workloads.find(w => w.id === 'swatch')?.description ?? '')}. Lit opaque pass time natively, per variant and encoding.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Material</th>${combos(report).filter(([v, e]) => native.results.some(x => x.variant === v && x.encoding === e)).map(([v, e]) => `<th>${esc(v)}<br>${esc(e)}</th>`).join('')}</tr></thead>
        <tbody>${report.kit.materials.map(m => `<tr><td>${esc(m.key)}</td>${combos(report).filter(([v, e]) => native.results.some(x => x.variant === v && x.encoding === e)).map(([v, e]) => { const x = find(native, v, e, 'swatch', m.key); return `<td>${x ? `${ms(lit(x) ?? x.gpu_ms)}<br><span class="cap">${mib(x.texture_bytes)}</span>` : '–'}</td>`; }).join('')}</tr>`).join('')}</tbody>
      </table></div>
    </section>` : ''}
    <section class="section" id="limitations">
      <h2>Limitations</h2>
      <ul>${report.limitations.map(l => `<li>${esc(l)}</li>`).join('')}</ul>
    </section>
    ${report.gpu_generation ? gpuGeneration(report.gpu_generation) : ''}
    <footer>${build?.sha ? `Site built from <a href="${REPO}/commit/${esc(build.sha)}">${esc(build.sha.slice(0, 7))}</a>. ` : ''}<a href="${REPO}/blob/main/docs/material-bench.md">How it is measured</a>. <a href="${REPO}">Source</a>.</footer>
  </div>`;
}
