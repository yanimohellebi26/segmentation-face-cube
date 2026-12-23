// Démo : génère un cube, déplie son nuage de points en patron, compare les deux étiquetages sous
// les 24 rotations du cube, puis exécute PointNet (ONNX Runtime Web, dans le navigateur) et
// montre ses erreurs face par face. Aucun serveur d'inférence, aucune clé.
import { FACE_NAMES, NUM_CLASSES, Rng, accuracy, argmaxRows, generateCube, preprocess, rotate } from "./cube.js";
import {
  PLACES, bestFrame, corners, faceOf, labelsAfter, labelsBefore, multiply, netEdges, scaleRotation, symmetries,
  tabOutline, transpose, unfold,
} from "./patron.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const NUM_POINTS = 1024;
const TRAINING_NOISE = 0.02;
const BENCH_CUBES = 100;

// Six papiers mats : une teinte par axe, le ton clair pour le côté négatif.
const PAPERS = ["#5f93c4", "#bcd3e6", "#d97b50", "#f0c09a", "#55a083", "#b9dac5"];
const BLANK = "#eceae5";
const INK = "#000000";
const ROTATIONS = symmetries();
const PLACE_NAMES = Object.keys(PLACES);
// Place de chaque face sur la croix couchée, celle du patron des erreurs.
const WHERE = { base: "centre", right: "droite", left: "gauche", up: "haut", down: "bas", back: "bout" };

const $ = (id) => document.getElementById(id);
const percent = new Intl.NumberFormat("fr-FR", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat("fr-FR");
const decimal = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

const state = {
  seed: 0,
  noise: TRAINING_NOISE,
  sample: null,
  preds: null,
  session: null,
  view: { elev: 24, azim: 35 },
  frame: ROTATIONS[0], // repère du patron dans celui du cube
  local: null, // points dans le repère du patron, demi-côté 1
  rotation: 0, // indice dans ROTATIONS
  unfolded: calm.matches ? 1 : 0, // 0 : cube fermé, 1 : patron à plat
  moving: null, // étiquettes en route vers leur nouvelle face
  paper: true,
  dragging: null,
  busy: false,
};

const after = () => labelsAfter(state.sample.rotation, ROTATIONS[state.rotation]);
const panels = [
  { canvas: $("before"), labels: () => labelsBefore(ROTATIONS[state.rotation]), travels: true },
  { canvas: $("after"), labels: after },
  { canvas: $("errors"), labels: after, errors: true },
];

// ---------------------------------------------------------------- rendu

const mix = (a, b, k) => a + (b - a) * k;
const ease = (k) => (k < 0.5 ? 4 * k ** 3 : 1 - (-2 * k + 2) ** 3 / 2);

/** Orientation du cube observé, vue par la caméra. */
function pose() {
  const e = (state.view.elev * Math.PI) / 180;
  const a = (state.view.azim * Math.PI) / 180;
  const camera = [
    [-Math.sin(a), Math.cos(a), 0],
    [-Math.sin(e) * Math.cos(a), -Math.sin(e) * Math.sin(a), Math.cos(e)],
    [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)],
  ];
  return multiply(camera, state.sample.rotation);
}

/** Tourne la caméra autour du cube jusqu'à voir trois faces, la moins visible l'étant le plus possible. */
function aimCamera() {
  let best = { azim: 0, score: -1 };
  for (let azim = 0; azim < 360; azim += 5) {
    state.view = { elev: 24, azim };
    const score = Math.min(...pose()[2].map(Math.abs));
    if (score > best.score) best = { azim, score };
  }
  state.view.azim = best.azim;
}

/** Emplacement (0 à 5) qui se trouve à une place donnée du patron. */
const slotAt = (place) => faceOf(rotate(state.frame, PLACES[place]));

function drawPanel(panel) {
  const { canvas } = panel;
  const dpr = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * dpr);
  const height = Math.round(canvas.clientHeight * dpr);
  if (!width || !height) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  ctx.lineJoin = "round";

  const t = state.unfolded;
  const wide = width > height;
  const flatScale = Math.min(width / (wide ? 8.8 : 6.8), height / (wide ? 6.8 : 8.8));
  // À mi-chemin la croix est penchée et déborderait du cadre : elle recule un peu.
  const scale = mix(Math.min(width, height) / 4, flatScale, t) * (1 - 0.24 * Math.sin(Math.PI * t));
  const shift = wide ? [t, 0] : [0, -t]; // centre de la croix
  const m = scaleRotation(multiply(pose(), state.frame), 1 - t);
  const project = (p) => {
    const q = rotate(m, [p[0] - shift[0], p[1] - shift[1], p[2]]);
    return [width / 2 + scale * q[0], height / 2 - scale * q[1], q[2]];
  };
  const trace = (pts) => {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.closePath();
  };
  const line = dpr * (width / dpr > 300 ? 1.75 : 1.1);
  const { folds, cuts, tabs } = netEdges(wide);
  const labels = panel.labels();
  const moving = panel.travels && t === 1 ? state.moving : null;

  const faces = PLACE_NAMES.map((place) => {
    const centre = project(unfold(PLACES[place], place, t, wide));
    // Côté imprimé visible : un point juste au-dessus de la face est plus proche de l'observateur.
    const lifted = project(unfold(PLACES[place].map((v) => v * 1.01), place, t, wide));
    return {
      place,
      slot: slotAt(place),
      outline: corners(place).map((p) => project(unfold(p, place, t, wide))),
      centre,
      front: lifted[2] > centre[2] + 1e-6,
    };
  }).sort((a, b) => a.centre[2] - b.centre[2]);

  const placeOf = [];
  for (const { place, slot } of faces) placeOf[slot] = place;
  const { count, faces: slots, labels: truth } = state.sample;
  const dots = Object.fromEntries(PLACE_NAMES.map((place) => [place, []]));
  for (let j = 0; j < count; j++) {
    const place = placeOf[slots[j]];
    const [x, y] = project(unfold(state.local[j], place, t, wide));
    dots[place].push([x, y, j]);
  }

  const size = Math.max(0.9 * dpr, scale * 0.024);
  const drawDots = (place) => {
    const wrong = [];
    ctx.fillStyle = INK;
    ctx.globalAlpha = panel.errors ? 0.35 : 0.85;
    for (const dot of dots[place]) {
      if (panel.errors && state.preds && state.preds[dot[2]] !== truth[dot[2]]) {
        wrong.push(dot);
        continue;
      }
      ctx.beginPath();
      ctx.arc(dot[0], dot[1], size, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.lineWidth = Math.max(dpr, size * 0.7);
    ctx.strokeStyle = INK;
    for (const [x, y, j] of wrong) {
      ctx.fillStyle = PAPERS[state.preds[j]];
      ctx.beginPath();
      ctx.arc(x, y, size * 2.3, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  };

  const sticker = (x, y, label) => {
    const text = Math.max(11 * dpr, Math.min(20 * dpr, scale * 0.42));
    const w = text * 1.9;
    const h = text * 1.35;
    ctx.font = `700 ${text}px "Bricolage Grotesque", sans-serif`;
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = INK;
    ctx.lineWidth = dpr;
    ctx.fillRect(x - w / 2, y - h / 2, w, h);
    ctx.strokeRect(x - w / 2, y - h / 2, w, h);
    ctx.fillStyle = INK;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(FACE_NAMES[label], x, y + text * 0.06);
  };

  if (!state.paper) { // ce que reçoit le réseau : des points, sans face ni couleur
    for (const place of PLACE_NAMES) drawDots(place);
    return;
  }

  ctx.lineWidth = line;
  ctx.strokeStyle = INK;
  if (t > 0) {
    ctx.fillStyle = BLANK;
    for (const tab of tabs) {
      trace(tabOutline(tab, t, wide).map(project));
      ctx.fill();
      ctx.stroke();
    }
  }

  for (const face of faces) {
    trace(face.outline);
    ctx.fillStyle = face.front && !moving ? PAPERS[labels[face.slot]] : BLANK;
    ctx.fill();
    if (t < 1) {
      ctx.strokeStyle = INK;
      ctx.lineWidth = line;
      ctx.stroke();
      if (face.front) drawDots(face.place);
    }
  }

  const stickers = [];
  if (moving) {
    const k = ease(moving.progress);
    const at = Object.fromEntries(faces.map((f) => [f.slot, f.centre]));
    for (let label = 0; label < NUM_CLASSES; label++) {
      const from = at[moving.from.indexOf(label)];
      const to = at[labels.indexOf(label)];
      const x = mix(from[0], to[0], k);
      const y = mix(from[1], to[1], k);
      ctx.fillStyle = PAPERS[label];
      ctx.fillRect(x - scale, y - scale, 2 * scale, 2 * scale);
      stickers.push([x, y, label]);
    }
  } else {
    for (const f of faces) if (f.front) stickers.push([f.centre[0], f.centre[1], labels[f.slot]]);
  }

  if (t === 1) {
    for (const place of PLACE_NAMES) drawDots(place);
    ctx.strokeStyle = INK;
    ctx.lineWidth = line;
    const stroke = (edges) => {
      ctx.beginPath();
      for (const { place, from, to } of edges) {
        const [a, b] = [from, to].map((p) => project(unfold(p, place, 1, wide)));
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
      }
      ctx.stroke();
    };
    stroke(cuts.filter((edge) => !tabs.includes(edge)));
    ctx.setLineDash([4 * dpr, 3 * dpr]);
    stroke([...folds, ...tabs]);
    ctx.setLineDash([]);
  }
  if (t === 1 || t === 0) for (const s of stickers) sticker(...s);
}

function draw() {
  if (state.sample) panels.forEach(drawPanel);
}

// ---------------------------------------------------------------- mouvements

/** Anime une valeur de 0 à 1 ; un seul mouvement à la fois, immédiat si l'utilisateur les refuse. */
let motion = 0;

function animate(duration, step) {
  const token = ++motion;
  if (calm.matches) {
    step(1);
    draw();
    return;
  }
  const start = performance.now();
  const tick = (now) => {
    if (token !== motion) return;
    const k = Math.max(0, Math.min(1, (now - start) / duration));
    step(k);
    draw();
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

let foldTarget = 1;

function foldTo(target) {
  foldTarget = target;
  $("fold").textContent = target ? "Replier le cube" : "Déplier le cube";
  $("fold-hint").hidden = Boolean(target);
  for (const { canvas } of panels) canvas.classList.toggle("draggable", !target);
  state.moving = null;
  if (target && state.unfolded === 0) { // le cube a pu être tourné à la main
    setFrame();
    updateAltText();
    showErrors();
  }
  const from = state.unfolded;
  animate(1300, (k) => { state.unfolded = k === 1 ? target : mix(from, target, ease(k)); });
}

function describe(rotation) {
  const trace = Math.round(rotation[0][0] + rotation[1][1] + rotation[2][2]);
  if (trace === 1) return "un quart de tour";
  return trace === 0 ? "un tiers de tour autour d'une diagonale" : "un demi-tour";
}

function applyRotation() {
  const from = labelsBefore(ROTATIONS[state.rotation]);
  let next = state.rotation;
  while (next === state.rotation) next = 1 + Math.floor(Math.random() * (ROTATIONS.length - 1));
  state.rotation = next;
  state.unfolded = foldTarget; // termine un pliage en cours
  const changed = labelsBefore(ROTATIONS[next]).filter((label, slot) => label !== from[slot]).length;
  $("told").textContent = `Rotation ${next + 1} sur 24, ${describe(ROTATIONS[next])}. Aucun point ne bouge. `
    + `Étiquettes changées : ${changed} sur 6 à gauche, 0 à droite.`;
  updateAltText();
  state.moving = { from, progress: 0 };
  animate(750, (k) => { state.moving = k === 1 ? null : { from, progress: k }; });
}

// ---------------------------------------------------------------- cube et inférence

function setStatus(text) {
  $("status").textContent = text;
  $("status").hidden = !text;
}

function updateHash() {
  history.replaceState(null, "", `#cube=${state.seed}&bruit=${state.noise}`);
}

function makeSample(seed, noise) {
  const rng = new Rng(seed);
  const cube = generateCube(rng, { noise });
  const { labelsPerFace, rotation, scale } = cube;
  return { ...preprocess(cube, rng, NUM_POINTS), labelsPerFace, rotation, scale };
}

/** Choisit le repère du patron d'après la vue, et y replace les points. */
function setFrame() {
  state.frame = bestFrame(pose());
  const { points, mean, radius, rotation, scale, count } = state.sample;
  const inverse = transpose(multiply(rotation, state.frame));
  state.local = Array.from({ length: count }, (_, j) => rotate(
    inverse,
    [0, 1, 2].map((d) => (points[3 * j + d] * radius + mean[d]) / scale),
  ));
}

// Une seule inférence à la fois sur la session : les demandes sont mises en file.
let queue = Promise.resolve();

function predict(sample) {
  const job = queue.then(async () => {
    const input = new state.ort.Tensor("float32", sample.points, [1, NUM_POINTS, 3]);
    const start = performance.now();
    const output = await state.session.run({ points: input });
    return { preds: argmaxRows(output.logits.data, NUM_POINTS), ms: performance.now() - start };
  });
  queue = job.catch(() => {});
  return job;
}

let latest = 0;

async function showCube(seed) {
  const token = ++latest;
  const first = !state.sample;
  const fresh = !first && seed !== state.seed;
  const sample = makeSample(seed, state.noise);
  state.seed = seed;
  state.sample = sample;
  state.preds = null;
  if (fresh) {
    motion++; // arrête le mouvement du cube précédent
    state.rotation = 0;
    state.moving = null;
    state.unfolded = foldTarget;
    $("told").textContent = "";
  }
  if (first || fresh) aimCamera();
  setFrame();
  $("seed").textContent = integer.format(seed);
  const classes = new Set(sample.labelsPerFace).size;
  $("shared").hidden = classes === NUM_CLASSES;
  $("shared").textContent = "Ce cube est posé de travers : deux faces voisines penchent vers le même axe et portent la même "
    + `étiquette, leurs opposées aussi. Il ne reste que ${classes} étiquettes sur 6. PointNet se trompe davantage sur ces cubes.`;
  updateHash();
  updateAltText();
  showErrors();
  draw();
  if (state.session) {
    const { preds, ms } = await predict(sample);
    if (token !== latest) return; // un autre cube ou un autre bruit a été demandé entre-temps
    state.preds = preds;
    $("time").textContent = `${Math.max(1, Math.round(ms))} ms`;
    showErrors();
    draw();
  }
}

/** Les chiffres en marge du patron : total, puis erreurs de chaque face. */
function showErrors() {
  const { sample, preds } = state;
  const result = preds && accuracy(sample.labels, preds);
  $("acc").textContent = result ? percent.format(result.accuracy) : "…";
  $("err").textContent = result
    ? `de points bien classés, ${integer.format(result.errors)} erreurs sur ${integer.format(NUM_POINTS)}`
    : "en attente de PointNet";
  $("by-face").innerHTML = PLACE_NAMES.map((place) => {
    const slot = slotAt(place);
    const label = sample.labelsPerFace[slot];
    const taken = new Array(NUM_CLASSES).fill(0);
    let total = 0;
    for (let j = 0; j < sample.count; j++) {
      if (sample.faces[j] !== slot) continue;
      total++;
      if (preds && preds[j] !== label) taken[preds[j]]++;
    }
    const wrong = taken.reduce((a, b) => a + b, 0);
    const worst = taken.indexOf(Math.max(...taken));
    const detail = wrong ? `${FACE_NAMES[worst]} (${taken[worst]})` : "";
    return `<tr><th scope="row"><span class="swatch" style="background:${PAPERS[label]}"></span>${FACE_NAMES[label]} <span class="where">${WHERE[place]}</span></th>`
      + `<td>${preds ? wrong : "…"} sur ${total}</td><td>${detail}</td></tr>`;
  }).join("");
}

function updateAltText() {
  const order = "au centre, à droite, à gauche, en haut, en bas, au dos";
  const list = (labels) => PLACE_NAMES.map((place) => FACE_NAMES[labels[slotAt(place)]]).join(", ");
  $("before").setAttribute("aria-label", `Patron étiqueté avant la rotation (${order}) : ${list(panels[0].labels())}`);
  $("after").setAttribute("aria-label", `Patron étiqueté après la rotation (${order}) : ${list(panels[1].labels())}`);
}

function randomSeed() {
  return crypto.getRandomValues(new Uint32Array(1))[0] % 1_000_000;
}

async function runBenchmark() {
  if (!state.session || state.busy) return;
  state.busy = true;
  const button = $("bench");
  const progress = $("bench-progress");
  button.disabled = true;
  progress.hidden = false;
  progress.value = 0;
  progress.max = BENCH_CUBES;
  const first = randomSeed();
  const accs = [];
  for (let i = 0; i < BENCH_CUBES; i++) {
    const sample = makeSample(first + i, state.noise);
    const { preds } = await predict(sample);
    accs.push(accuracy(sample.labels, preds).accuracy);
    progress.value = i + 1;
    if (i % 5 === 4) await new Promise((resolve) => setTimeout(resolve, 0)); // laisse respirer l'interface
  }
  accs.sort((a, b) => a - b);
  const mean = accs.reduce((s, a) => s + a, 0) / accs.length;
  const median = (accs[BENCH_CUBES / 2 - 1] + accs[BENCH_CUBES / 2]) / 2;
  $("bench-result").innerHTML =
    `Précision moyenne : <strong>${percent.format(mean)}</strong> sur ${BENCH_CUBES} cubes ` +
    `(n° ${integer.format(first)} à ${integer.format(first + BENCH_CUBES - 1)}, bruit ${decimal.format(state.noise)}). ` +
    `Médiane ${percent.format(median)}, pire cube ${percent.format(accs[0])}.`;
  progress.hidden = true;
  button.disabled = false;
  state.busy = false;
}

async function loadModel() {
  setStatus("Chargement de PointNet (6,7 Mo) et d'ONNX Runtime…");
  try {
    const ort = await import(`${ORT_BASE}ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = 1;
    state.ort = ort;
    state.session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    setStatus("");
    $("bench").disabled = false;
    await showCube(state.seed);
  } catch (error) {
    console.error(error);
    setStatus("Le modèle n'a pas pu être chargé dans ce navigateur (WebAssembly requis). Les deux patrons du haut restent utilisables.");
  }
}

// ---------------------------------------------------------------- interface

function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  const seed = Number.parseInt(params.get("cube"), 10);
  const noise = Number.parseFloat(params.get("bruit"));
  return {
    seed: Number.isFinite(seed) && seed >= 0 ? seed : randomSeed(),
    noise: Number.isFinite(noise) && noise >= 0 && noise <= 0.08 ? noise : TRAINING_NOISE,
  };
}

function setNoise(value) {
  state.noise = value;
  $("noise").value = String(value);
  $("noise-value").textContent = decimal.format(value) + (Math.abs(value - TRAINING_NOISE) < 1e-9 ? " (entraînement)" : "");
}

function setupControls() {
  $("rotate").addEventListener("click", applyRotation);
  $("new").addEventListener("click", () => showCube(randomSeed()));
  $("fold").addEventListener("click", () => foldTo(foldTarget ? 0 : 1));
  $("bare").addEventListener("change", (event) => {
    state.paper = !event.target.checked;
    draw();
  });
  $("noise").addEventListener("input", (event) => {
    setNoise(Number.parseFloat(event.target.value));
    showCube(state.seed); // même cube, autre niveau de bruit
  });
  $("bench").addEventListener("click", runBenchmark);

  for (const { canvas } of panels) {
    canvas.addEventListener("pointerdown", (event) => {
      if (state.unfolded !== 0) return; // à plat, le doigt fait défiler la page
      state.dragging = { x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!state.dragging || state.unfolded !== 0) return;
      state.view.azim -= (event.clientX - state.dragging.x) * 0.5;
      state.view.elev = Math.max(-85, Math.min(85, state.view.elev + (event.clientY - state.dragging.y) * 0.5));
      state.dragging = { x: event.clientX, y: event.clientY };
      draw();
    });
    const stop = () => { state.dragging = null; };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);
  }
  new ResizeObserver(draw).observe(document.body);
  document.fonts.load('700 16px "Bricolage Grotesque"').then(draw);
}

const initial = readHash();
setNoise(initial.noise);
setupControls();
showCube(initial.seed);
// Le cube arrive fermé, puis se déplie une fois.
setTimeout(() => { if (state.unfolded === 0 && foldTarget === 1) foldTo(1); }, 500);
loadModel();
