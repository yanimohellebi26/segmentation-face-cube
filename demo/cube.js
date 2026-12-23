// Génération des cubes dans le navigateur : portage de cube_seg/generator.py (étiquetage
// « world ») et du prétraitement de cube_seg/dataset.py (1 024 points, normalisation).
// Les lois de tirage sont celles du code Python ; le générateur pseudo-aléatoire diffère,
// donc les cubes ne sont pas les mêmes que ceux du jeu de test, seulement tirés de la même façon.

export const NUM_CLASSES = 6;
export const FACE_NAMES = ["+X", "−X", "+Y", "−Y", "+Z", "−Z"];
export const FACE_NORMALS = [
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
];
// Deux vecteurs qui engendrent le plan de chaque face.
const FACE_BASES = [
  [[0, 1, 0], [0, 0, 1]], [[0, 1, 0], [0, 0, 1]],
  [[1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]],
  [[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0]],
];

/** Générateur pseudo-aléatoire à graine (mulberry32) : uniforme et gaussienne. */
export class Rng {
  constructor(seed) {
    this.state = seed >>> 0;
    this.spare = null;
  }

  next() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  uniform(lo = 0, hi = 1) {
    return lo + (hi - lo) * this.next();
  }

  /** Loi normale (Box-Muller). */
  normal(mean = 0, std = 1) {
    if (this.spare !== null) {
      const z = this.spare;
      this.spare = null;
      return mean + std * z;
    }
    const u = 1 - this.next(); // dans ]0, 1] : log(u) fini
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return mean + std * r * Math.cos(2 * Math.PI * v);
  }
}

/** Rotation uniforme sur SO(3) à partir de trois uniformes (méthode de Shoemake, comme en Python). */
export function rotationFromUniforms(u1, u2, u3) {
  const w = Math.sqrt(1 - u1) * Math.sin(2 * Math.PI * u2);
  const x = Math.sqrt(1 - u1) * Math.cos(2 * Math.PI * u2);
  const y = Math.sqrt(u1) * Math.sin(2 * Math.PI * u3);
  const z = Math.sqrt(u1) * Math.cos(2 * Math.PI * u3);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

export function randomRotation(rng) {
  return rotationFromUniforms(rng.uniform(), rng.uniform(), rng.uniform());
}

/** R·v pour une matrice 3×3 et un vecteur de taille 3. */
export function rotate(r, v) {
  return [
    r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
    r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
    r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
  ];
}

/**
 * Étiquette « world » de chacune des 6 faces : indice de l'axe monde (±X, ±Y, ±Z) le plus
 * aligné avec la normale tournée (premier maximum en cas d'égalité, comme np.argmax).
 */
export function faceLabels(r) {
  return FACE_NORMALS.map((n) => {
    const m = rotate(r, n);
    let best = 0;
    let bestDot = -Infinity;
    FACE_NORMALS.forEach((axis, j) => {
      const dot = m[0] * axis[0] + m[1] * axis[1] + m[2] * axis[2];
      if (dot > bestDot) {
        bestDot = dot;
        best = j;
      }
    });
    return best;
  });
}

/**
 * Un cube bruité et tourné, mêmes lois de tirage que generate_cube() en Python : demi-côté
 * dans scaleRange, bruit gaussien d'écart-type noise × U(0,5 ; 1,5), points par face
 * pointsPerFace × U(1 − dv ; 1 + dv), rotation uniforme sur SO(3).
 * Renvoie les points (x, y, z à la suite), l'étiquette « world » de chaque point et la
 * normale tournée de sa face (pour l'affichage seulement, le modèle ne la voit pas).
 */
export function generateCube(rng, {
  pointsPerFace = 400,
  noise = 0.02,
  scaleRange = [0.7, 1.3],
  densityVariation = 0.2,
} = {}) {
  const scale = rng.uniform(scaleRange[0], scaleRange[1]);
  const noiseStd = noise * rng.uniform(0.5, 1.5);
  const n = Math.max(1, Math.floor(pointsPerFace * rng.uniform(1 - densityVariation, 1 + densityVariation)));
  const rotation = randomRotation(rng);
  const labelsPerFace = faceLabels(rotation);

  const count = NUM_CLASSES * n;
  const points = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const labels = new Uint8Array(count);
  const faces = new Uint8Array(count);
  let i = 0;
  for (let f = 0; f < NUM_CLASSES; f++) {
    const [b0, b1] = FACE_BASES[f];
    const normal = FACE_NORMALS[f];
    const rotatedNormal = rotate(rotation, normal);
    for (let k = 0; k < n; k++, i++) {
      const u = rng.uniform(-1, 1) * scale;
      const v = rng.uniform(-1, 1) * scale;
      const p = [0, 1, 2].map(
        (d) => normal[d] * scale + u * b0[d] + v * b1[d] + rng.normal(0, noiseStd),
      );
      points.set(rotate(rotation, p), 3 * i);
      normals.set(rotatedNormal, 3 * i);
      labels[i] = labelsPerFace[f];
      faces[i] = f;
    }
  }
  return { points, normals, labels, faces, count, rotation, scale, noiseStd, labelsPerFace };
}

/**
 * Sous-échantillonne k points (sans remise s'il y en a assez, comme CubeDataset) puis
 * normalise : centrage sur la moyenne et division par la plus grande norme. La face d'origine
 * de chaque point, la moyenne et le rayon servent à l'affichage, le modèle ne les voit pas.
 */
export function preprocess(cube, rng, k = 1024) {
  const index = Array.from({ length: cube.count }, (_, j) => j);
  const chosen = new Array(k);
  if (cube.count >= k) {
    for (let j = 0; j < k; j++) { // Fisher-Yates partiel
      const r = j + Math.floor(rng.next() * (cube.count - j));
      [index[j], index[r]] = [index[r], index[j]];
      chosen[j] = index[j];
    }
  } else {
    for (let j = 0; j < k; j++) chosen[j] = Math.floor(rng.next() * cube.count);
  }

  const points = new Float32Array(k * 3);
  const normals = new Float32Array(k * 3);
  const labels = new Uint8Array(k);
  const faces = new Uint8Array(k);
  const mean = [0, 0, 0];
  chosen.forEach((src, j) => {
    for (let d = 0; d < 3; d++) {
      points[3 * j + d] = cube.points[3 * src + d];
      normals[3 * j + d] = cube.normals[3 * src + d];
      mean[d] += cube.points[3 * src + d] / k;
    }
    labels[j] = cube.labels[src];
    faces[j] = cube.faces[src];
  });
  let radius = 0;
  for (let j = 0; j < k; j++) {
    let r2 = 0;
    for (let d = 0; d < 3; d++) {
      points[3 * j + d] -= mean[d];
      r2 += points[3 * j + d] ** 2;
    }
    radius = Math.max(radius, Math.sqrt(r2));
  }
  if (radius > 0) for (let j = 0; j < 3 * k; j++) points[j] /= radius;
  return { points, normals, labels, faces, mean, radius, count: k };
}

/** Indice du maximum de chaque ligne de logits (k × NUM_CLASSES). */
export function argmaxRows(logits, k, classes = NUM_CLASSES) {
  const out = new Uint8Array(k);
  for (let j = 0; j < k; j++) {
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if (logits[j * classes + c] > logits[j * classes + best]) best = c;
    }
    out[j] = best;
  }
  return out;
}

/** Précision point par point et nombre d'erreurs. */
export function accuracy(labels, preds) {
  let errors = 0;
  for (let j = 0; j < labels.length; j++) if (labels[j] !== preds[j]) errors++;
  return { accuracy: 1 - errors / labels.length, errors };
}
