// Géométrie du patron : les 24 rotations du cube, les deux façons d'étiqueter ses faces, et le
// dépliage en croix. Fonctions pures, testées par tests/demo_patron.test.mjs.
//
// Vocabulaire : un « emplacement » (0 à 5) est une face du cube telle qu'on l'observe dans
// l'espace, numérotée par sa normale avant la pose R. Une rotation S du cube sur lui-même ne
// déplace aucun emplacement ; elle change seulement la face qui l'occupe.
import { FACE_NORMALS, faceLabels, rotate } from "./cube.js";

export function multiply(a, b) {
  return a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
}

export function transpose(m) {
  return [0, 1, 2].map((i) => [m[0][i], m[1][i], m[2][i]]);
}

/** Les 24 rotations qui ramènent le cube sur lui-même ; la première est l'identité. */
export function symmetries() {
  const out = [];
  for (const x of FACE_NORMALS) {
    for (const y of FACE_NORMALS) {
      if (x[0] * y[0] + x[1] * y[1] + x[2] * y[2] !== 0) continue;
      const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
      out.push(transpose([x, y, z]));
    }
  }
  const trace = (m) => m[0][0] + m[1][1] + m[2][2];
  return out.sort((a, b) => trace(b) - trace(a));
}

/** Numéro de la face dont la normale est v (v est l'un des six axes signés). */
export function faceOf(v) {
  return FACE_NORMALS.findIndex((n) => n[0] * v[0] + n[1] * v[1] + n[2] * v[2] > 0.5);
}

/** Étiquetage d'origine, avant rotation : chaque emplacement porte le numéro de la face qui l'occupe. */
export function labelsBefore(s) {
  const out = new Array(6);
  FACE_NORMALS.forEach((n, face) => { out[faceOf(rotate(s, n))] = face; });
  return out;
}

/** Étiquetage corrigé, après rotation : faceLabels(R·S), rangé par emplacement. */
export function labelsAfter(r, s) {
  const labels = faceLabels(multiply(r, s));
  const out = new Array(6);
  FACE_NORMALS.forEach((n, face) => { out[faceOf(rotate(s, n))] = labels[face]; });
  return out;
}

/** Parmi les 24 repères du cube, celui que la pose `view` présente le plus de face et d'aplomb. */
export function bestFrame(view) {
  let best = null;
  let bestTrace = -Infinity;
  for (const b of symmetries()) {
    const m = multiply(view, b);
    const trace = m[0][0] + m[1][1] + m[2][2];
    if (trace > bestTrace) {
      bestTrace = trace;
      best = b;
    }
  }
  return best;
}

/** Même axe que la rotation m, angle multiplié par k (k = 0 : identité ; k = 1 : m). */
export function scaleRotation(m, k) {
  const angle = Math.acos(Math.max(-1, Math.min(1, (m[0][0] + m[1][1] + m[2][2] - 1) / 2)));
  if (angle < 1e-9) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const f = 1 / (2 * Math.sin(angle));
  const [x, y, z] = [(m[2][1] - m[1][2]) * f, (m[0][2] - m[2][0]) * f, (m[1][0] - m[0][1]) * f];
  const c = Math.cos(angle * k);
  const s = Math.sin(angle * k);
  const d = 1 - c;
  return [
    [c + x * x * d, x * y * d - z * s, x * z * d + y * s],
    [x * y * d + z * s, c + y * y * d, y * z * d - x * s],
    [x * z * d - y * s, y * z * d + x * s, c + z * z * d],
  ];
}

// ---------------------------------------------------------------- dépliage
//
// Repère du patron : x à droite, y en haut, z vers l'observateur, cube de demi-côté 1. La face
// de base est z = 1. Chaque place est décrite par sa normale dans ce repère.

export const PLACES = {
  base: [0, 0, 1],
  right: [1, 0, 0],
  left: [-1, 0, 0],
  up: [0, 1, 0],
  down: [0, -1, 0],
  back: [0, 0, -1],
};

/** La dernière face prolonge la droite (croix couchée) ou le bas (croix debout). */
const backParent = (wide) => (wide ? "right" : "down");

/** Fait tourner p autour de l'arête (x = 1, z = level) du côté `place`. */
function hinge(p, place, level, angle) {
  const n = PLACES[place];
  const axis = n[0] !== 0 ? 0 : 1;
  const sign = n[axis];
  const dx = sign * p[axis] - 1;
  const dz = p[2] - level;
  const out = [...p];
  out[axis] = sign * (1 + dx * Math.cos(angle) - dz * Math.sin(angle));
  out[2] = level + dx * Math.sin(angle) + dz * Math.cos(angle);
  return out;
}

/** Position d'un point p de la face `place` quand le cube est déplié à la fraction t (0 à 1). */
export function unfold(p, place, t, wide) {
  const angle = (t * Math.PI) / 2;
  if (place === "base") return p;
  if (place === "back") return hinge(hinge(p, backParent(wide), -1, angle), backParent(wide), 1, angle);
  return hinge(p, place, 1, angle);
}

/** Les quatre coins d'une face, dans l'ordre du contour. */
export function corners(place) {
  const n = PLACES[place];
  const axis = n.findIndex((v) => v !== 0);
  const [i, j] = [0, 1, 2].filter((d) => d !== axis);
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => {
    const p = [0, 0, 0];
    p[axis] = n[axis];
    p[i] = u;
    p[j] = v;
    return p;
  });
}

/**
 * Les arêtes du patron : `folds` (5 plis entre deux faces attachées), `cuts` (14 bords coupés)
 * et `tabs` (7 languettes, une par arête à recoller). Coins donnés sur le cube fermé.
 */
export function netEdges(wide) {
  const parents = { right: "base", left: "base", up: "base", down: "base", back: backParent(wide) };
  const attached = (a, b) => parents[a] === b || parents[b] === a;
  const folds = [];
  const cuts = [];
  const tabs = [];
  const seen = new Set();
  for (const place of Object.keys(PLACES)) {
    const c = corners(place);
    for (let k = 0; k < 4; k++) {
      const from = c[k];
      const to = c[(k + 1) % 4];
      const other = Object.keys(PLACES).find((name) => name !== place
        && [from, to].every((p) => PLACES[name].reduce((s, v, d) => s + v * p[d], 0) === 1));
      const key = [place, other].sort().join();
      const edge = { place, other, from, to };
      if (!attached(place, other)) {
        cuts.push(edge);
        if (!seen.has(key)) tabs.push(edge);
      } else if (!seen.has(key)) {
        folds.push(edge);
      }
      seen.add(key);
    }
  }
  return { folds, cuts, tabs };
}

/** Contour d'une languette : repliée contre la face voisine à t = 0, à plat dehors à t = 1. */
export function tabOutline({ place, other, from, to }, t, wide, depth = 0.34, inset = 0.16) {
  const c = Math.cos((t * Math.PI) / 2);
  const s = Math.sin((t * Math.PI) / 2);
  const reach = [0, 1, 2].map((d) => depth * (s * PLACES[other][d] - c * PLACES[place][d]));
  const mix = (k, out) => from.map((v, d) => v + k * (to[d] - v) + (out ? reach[d] : 0));
  return [mix(0.03, false), mix(inset, true), mix(1 - inset, true), mix(0.97, false)]
    .map((p) => unfold(p, place, t, wide));
}
