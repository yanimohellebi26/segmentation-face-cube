// Démo : génère un cube, exécute PointNet (ONNX Runtime Web, dans le navigateur) et affiche
// vérité terrain, prédiction et erreurs. Aucun serveur d'inférence, aucune clé.
import { FACE_NAMES, NUM_CLASSES, Rng, accuracy, argmaxRows, generateCube, preprocess } from "./cube.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const NUM_POINTS = 1024;
const TRAINING_NOISE = 0.02;
const BENCH_CUBES = 100;

// Même palette que les figures du README (cube_seg/figures.py).
const FACE_COLORS = ["#1757ac", "#519ced", "#b5430f", "#f47230", "#00806a", "#00b894"];
const ERROR_COLOR = "#dc3c3d";
const CORRECT_COLOR = "#c9c9c9";

const $ = (id) => document.getElementById(id);
const percent = new Intl.NumberFormat("fr-FR", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat("fr-FR");
const decimal = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

const state = {
  seed: 0,
  noise: TRAINING_NOISE,
  sample: null,
  preds: null,
  session: null,
  view: { elev: 22, azim: 35 },
  spinning: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  showHidden: false,
  dragging: null,
  busy: false,
};

const panels = [
  { canvas: $("truth"), color: (j) => FACE_COLORS[state.sample.labels[j]] },
  { canvas: $("pred"), color: (j) => (state.preds ? FACE_COLORS[state.preds[j]] : null) },
  { canvas: $("errors"), color: (j) => (state.preds ? (state.preds[j] === state.sample.labels[j] ? CORRECT_COLOR : ERROR_COLOR) : null), errors: true },
];

// ---------------------------------------------------------------- rendu

function resizeCanvases() {
  const dpr = window.devicePixelRatio || 1;
  for (const { canvas } of panels) {
    const size = Math.round(canvas.clientWidth * dpr);
    if (canvas.width !== size) {
      canvas.width = size;
      canvas.height = size;
    }
  }
}

function camera() {
  const e = (state.view.elev * Math.PI) / 180;
  const a = (state.view.azim * Math.PI) / 180;
  return {
    toViewer: [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)],
    right: [-Math.sin(a), Math.cos(a), 0],
    up: [-Math.sin(e) * Math.cos(a), -Math.sin(e) * Math.sin(a), Math.cos(e)],
  };
}

function draw() {
  if (!state.sample) return;
  resizeCanvases();
  const { points, normals, count } = state.sample;
  const cam = camera();
  const dot = (v, arr, j) => v[0] * arr[3 * j] + v[1] * arr[3 * j + 1] + v[2] * arr[3 * j + 2];
  const depth = new Float32Array(count);
  const facing = new Float32Array(count);
  for (let j = 0; j < count; j++) {
    depth[j] = dot(cam.toViewer, points, j);
    facing[j] = dot(cam.toViewer, normals, j);
  }
  const order = Array.from({ length: count }, (_, j) => j).sort((p, q) => depth[p] - depth[q]);

  for (const panel of panels) {
    const { canvas } = panel;
    const ctx = canvas.getContext("2d");
    const size = canvas.width;
    const scale = size * 0.42;
    const radius = Math.max(1.5, size / 170);
    ctx.clearRect(0, 0, size, size);
    if (panel.color(0) === null) continue;
    // Panneau des erreurs : toutes les faces, erreurs au premier plan (comme le README).
    const sequence = panel.errors
      ? [...order.filter((j) => state.preds[j] === state.sample.labels[j]), ...order.filter((j) => state.preds[j] !== state.sample.labels[j])]
      : order;
    for (const j of sequence) {
      const front = facing[j] > 0;
      const isError = panel.errors && state.preds[j] !== state.sample.labels[j];
      if (!front && !state.showHidden && !isError) continue;
      ctx.globalAlpha = front || isError ? 1 : 0.16;
      ctx.fillStyle = panel.color(j);
      const x = size / 2 + scale * dot(cam.right, points, j);
      const y = size / 2 - scale * dot(cam.up, points, j);
      ctx.beginPath();
      ctx.arc(x, y, isError ? radius * 1.25 : radius, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
}

function loop() {
  if (state.spinning && !state.dragging) {
    state.view.azim = (state.view.azim + 0.35) % 360;
    draw();
  }
  requestAnimationFrame(loop);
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
  return { ...preprocess(cube, rng, NUM_POINTS), labelsPerFace: cube.labelsPerFace };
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
  const sample = makeSample(seed, state.noise);
  state.seed = seed;
  state.sample = sample;
  state.preds = null;
  $("seed").textContent = integer.format(seed);
  const classes = new Set(sample.labelsPerFace).size;
  $("classes").textContent = classes === NUM_CLASSES ? "6 sur 6" : `${classes} sur 6 (des faces partagent un axe)`;
  updateHash();
  if (state.session) {
    const { preds, ms } = await predict(sample);
    if (token !== latest) return; // un autre cube ou un autre bruit a été demandé entre-temps
    state.preds = preds;
    const { accuracy: acc, errors } = accuracy(sample.labels, preds);
    $("acc").textContent = percent.format(acc);
    $("err").textContent = `${integer.format(errors)} sur ${integer.format(NUM_POINTS)}`;
    $("time").textContent = `${Math.max(1, Math.round(ms))} ms`;
  }
  draw();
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
    `(cubes n° ${integer.format(first)} à ${integer.format(first + BENCH_CUBES - 1)}, bruit ${decimal.format(state.noise)}) · ` +
    `médiane ${percent.format(median)} · pire cube ${percent.format(accs[0])}.`;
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
    setStatus("Le modèle n'a pas pu être chargé dans ce navigateur (WebAssembly requis). La vérité terrain reste affichée.");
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
  $("legend").innerHTML = FACE_NAMES.map(
    (name, i) => `<li><span class="swatch" style="background:${FACE_COLORS[i]}"></span>face ${name}</li>`,
  ).join("");

  $("new").addEventListener("click", () => showCube(randomSeed()));
  $("noise").addEventListener("input", (event) => {
    setNoise(Number.parseFloat(event.target.value));
    showCube(state.seed); // même cube, autre niveau de bruit
  });
  $("hidden").addEventListener("change", (event) => {
    state.showHidden = event.target.checked;
    draw();
  });
  const spin = $("spin");
  const syncSpin = () => {
    spin.textContent = state.spinning ? "Arrêter la rotation" : "Faire tourner";
    spin.setAttribute("aria-pressed", String(state.spinning));
  };
  spin.addEventListener("click", () => {
    state.spinning = !state.spinning;
    syncSpin();
  });
  syncSpin();
  $("bench").addEventListener("click", runBenchmark);

  for (const { canvas } of panels) {
    canvas.addEventListener("pointerdown", (event) => {
      state.dragging = { x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!state.dragging) return;
      state.view.azim -= (event.clientX - state.dragging.x) * 0.5;
      state.view.elev = Math.max(-85, Math.min(85, state.view.elev + (event.clientY - state.dragging.y) * 0.5));
      state.dragging = { x: event.clientX, y: event.clientY };
      draw();
    });
    const stop = () => { state.dragging = null; };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);
  }
  window.addEventListener("resize", draw);
}

const initial = readHash();
setNoise(initial.noise);
setupControls();
showCube(initial.seed);
requestAnimationFrame(loop);
loadModel();
