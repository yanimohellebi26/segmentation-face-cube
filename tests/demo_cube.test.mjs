// Tests du générateur JavaScript de la démo (demo/cube.js) : node --test tests/
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  FACE_NORMALS, NUM_CLASSES, Rng, accuracy, argmaxRows, faceLabels, generateCube, preprocess,
  rotate, rotationFromUniforms,
} from "../demo/cube.js";

// Valeurs calculées par cube_seg.generator (méthode de Shoemake et face_labels(R, "world")).
const PYTHON_REFERENCE = [
  {
    u: [0.1, 0.2, 0.3],
    rotation: [
      [7.999999999999999e-1, 3.526711513754839e-1, 4.854101966249685e-1],
      [8.326672684688674e-17, 8.090169943749475e-1, -5.877852522924731e-1],
      [-6.0e-1, 4.702282018339785e-1, 6.472135954999578e-1],
    ],
    labels: [0, 1, 2, 3, 4, 5],
  },
  {
    u: [0.7, 0.05, 0.9],
    rotation: [
      [-0.40000000000000013, -0.7414763230457722, 0.5387140822017946],
      [-0.2832187535501882, -0.45901699437494736, -0.8420751370943497],
      [0.8716576952207087, -0.4894039857188658, -0.026393202250021508],
    ],
    labels: [4, 5, 1, 0, 3, 2],
  },
  {
    u: [0.42, 0.61, 0.13],
    rotation: [
      [0.16000000000000014, -0.12371856731360475, -0.9793333018446115],
      [-0.9851691643978782, -0.08230914425740865, -0.15055537948276554],
      [-0.06198159016664867, 0.9888978313625135, -0.1350531806620321],
    ],
    labels: [3, 2, 4, 5, 1, 0],
  },
];

test("la rotation et l'étiquetage world reproduisent le code Python", () => {
  for (const ref of PYTHON_REFERENCE) {
    const r = rotationFromUniforms(...ref.u);
    r.flat().forEach((v, i) => assert.ok(Math.abs(v - ref.rotation.flat()[i]) < 1e-12));
    assert.deepEqual(faceLabels(r), ref.labels);
  }
});

test("les rotations tirées sont orthogonales et directes", () => {
  const rng = new Rng(7);
  for (let t = 0; t < 50; t++) {
    const r = rotationFromUniforms(rng.uniform(), rng.uniform(), rng.uniform());
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
        assert.ok(Math.abs(dot - (i === j ? 1 : 0)) < 1e-12);
      }
    }
    const det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
      - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
      + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    assert.ok(Math.abs(det - 1) < 1e-12);
  }
});

test("même graine, même cube ; graine différente, cube différent", () => {
  const a = generateCube(new Rng(3));
  const b = generateCube(new Rng(3));
  const c = generateCube(new Rng(4));
  assert.deepEqual(a.points, b.points);
  assert.deepEqual(a.labels, b.labels);
  assert.notDeepEqual(a.points, c.points);
});

test("sans bruit, chaque point est sur sa face et porte l'étiquette de l'axe le plus proche de sa normale", () => {
  const rng = new Rng(11);
  for (let t = 0; t < 20; t++) {
    const cube = generateCube(rng, { noise: 0 });
    assert.equal(cube.count % NUM_CLASSES, 0);
    const n = cube.count / NUM_CLASSES;
    assert.ok(n >= 320 && n <= 480);
    assert.ok(cube.scale >= 0.7 && cube.scale <= 1.3);
    for (let i = 0; i < cube.count; i++) {
      const p = [0, 1, 2].map((d) => cube.points[3 * i + d]);
      const m = [0, 1, 2].map((d) => cube.normals[3 * i + d]);
      // Distance signée au plan de la face : demi-côté exactement.
      assert.ok(Math.abs(p[0] * m[0] + p[1] * m[1] + p[2] * m[2] - cube.scale) < 1e-5);
      const dots = FACE_NORMALS.map((a) => a[0] * m[0] + a[1] * m[1] + a[2] * m[2]);
      assert.equal(cube.labels[i], dots.indexOf(Math.max(...dots)));
    }
  }
});

test("le prétraitement garde 1 024 points centrés dans la sphère unité", () => {
  const rng = new Rng(5);
  const cube = generateCube(rng);
  const sample = preprocess(cube, rng, 1024);
  assert.equal(sample.points.length, 1024 * 3);
  const mean = [0, 0, 0];
  let radius = 0;
  for (let j = 0; j < 1024; j++) {
    const p = [0, 1, 2].map((d) => sample.points[3 * j + d]);
    p.forEach((v, d) => { mean[d] += v / 1024; });
    radius = Math.max(radius, Math.hypot(...p));
  }
  mean.forEach((v) => assert.ok(Math.abs(v) < 1e-5));
  assert.ok(Math.abs(radius - 1) < 1e-5);
});

test("sans remise : le sous-échantillon ne répète aucun point", () => {
  const rng = new Rng(9);
  const cube = generateCube(rng, { noise: 0.02 });
  const sample = preprocess(cube, rng, 1024);
  const seen = new Set();
  for (let j = 0; j < 1024; j++) {
    seen.add([0, 1, 2].map((d) => sample.points[3 * j + d].toFixed(6)).join(","));
  }
  assert.equal(seen.size, 1024);
});

test("argmax par ligne et précision", () => {
  const logits = new Float32Array([0, 2, 1, 0, 0, 0, 5, 0, 0, 0, 0, 1]);
  const preds = argmaxRows(logits, 2);
  assert.deepEqual([...preds], [1, 0]);
  assert.deepEqual(accuracy(new Uint8Array([1, 3]), preds), { accuracy: 0.5, errors: 1 });
  assert.deepEqual(rotate([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [1, 0, 0]), [0, 1, 0]);
});
