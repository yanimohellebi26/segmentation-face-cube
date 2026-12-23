// Tests du patron de la démo (demo/patron.js) : node --test tests/
import assert from "node:assert/strict";
import { test } from "node:test";

import { FACE_NORMALS, Rng, faceLabels, generateCube, preprocess, randomRotation, rotate } from "../demo/cube.js";
import {
  PLACES, bestFrame, corners, faceOf, labelsAfter, labelsBefore, multiply, netEdges, scaleRotation, symmetries,
  tabOutline, transpose, unfold,
} from "../demo/patron.js";

const near = (a, b, eps = 1e-9) => a.flat().forEach((v, i) => assert.ok(Math.abs(v - b.flat()[i]) < eps));
const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

test("il y a 24 rotations du cube, distinctes, directes, l'identité en tête", () => {
  const all = symmetries();
  assert.equal(all.length, 24);
  assert.equal(new Set(all.map((s) => s.flat().map((v) => v + 0).join())).size, 24);
  near(all[0], IDENTITY);
  for (const s of all) {
    near(multiply(s, transpose(s)), IDENTITY);
    const cross = [
      s[1][0] * s[2][1] - s[2][0] * s[1][1],
      s[2][0] * s[0][1] - s[0][0] * s[2][1],
      s[0][0] * s[1][1] - s[1][0] * s[0][1],
    ];
    near([cross], [[s[0][2], s[1][2], s[2][2]]]);
  }
});

test("24 cas : le nuage est le même, l'étiquetage avant rotation se permute, celui d'après ne bouge pas", () => {
  const rng = new Rng(17);
  for (let trial = 0; trial < 40; trial++) {
    const r = randomRotation(rng);
    const reference = faceLabels(r);
    const answers = new Set();
    symmetries().forEach((s, k) => {
      const rs = multiply(r, s);
      // Les six faces du cube posé par R·S occupent les mêmes plans que celles du cube posé par R.
      const slots = FACE_NORMALS.map((n) => {
        const m = rotate(rs, n);
        return FACE_NORMALS.findIndex((o) => rotate(r, o).every((v, d) => Math.abs(v - m[d]) < 1e-9));
      });
      assert.deepEqual([...slots].sort(), [0, 1, 2, 3, 4, 5]);

      const before = labelsBefore(s);
      slots.forEach((slot, face) => assert.equal(before[slot], face));
      assert.deepEqual([...before].sort(), [0, 1, 2, 3, 4, 5]);
      if (k > 0) assert.ok(before.some((face, slot) => face !== slot));
      answers.add(before.join());

      assert.deepEqual(labelsAfter(r, s), reference);
    });
    assert.equal(answers.size, 24); // un même nuage, 24 réponses attendues
  }
});

test("l'échantillon garde de quoi replacer chaque point sur sa face", () => {
  const rng = new Rng(23);
  const cube = generateCube(rng, { noise: 0 });
  const sample = preprocess(cube, rng, 1024);
  const inverse = transpose(cube.rotation);
  for (let j = 0; j < sample.count; j++) {
    const world = [0, 1, 2].map((d) => (sample.points[3 * j + d] * sample.radius + sample.mean[d]) / cube.scale);
    const q = rotate(inverse, world);
    const n = FACE_NORMALS[sample.faces[j]];
    assert.ok(Math.abs(q[0] * n[0] + q[1] * n[1] + q[2] * n[2] - 1) < 1e-5);
    assert.equal(sample.labels[j], labelsAfter(cube.rotation, IDENTITY)[sample.faces[j]]);
  }
});

test("replié, le patron est le cube ; déplié, six carrés à plat sans recouvrement", () => {
  for (const wide of [true, false]) {
    const cells = new Set();
    for (const place of Object.keys(PLACES)) {
      near(corners(place).map((p) => unfold(p, place, 0, wide)), corners(place));
      const flat = corners(place).map((p) => unfold(p, place, 1, wide));
      flat.forEach((p) => assert.ok(Math.abs(p[2] - 1) < 1e-9));
      const [x, y] = [0, 1].map((d) => Math.round(flat.reduce((s, p) => s + p[d], 0) / 4));
      assert.ok(x % 2 === 0 && y % 2 === 0);
      cells.add(`${x},${y}`);
    }
    assert.deepEqual(cells, new Set(["0,0", "2,0", "-2,0", "0,2", "0,-2", wide ? "4,0" : "0,-4"]));
  }
});

test("le patron a 5 plis, 14 bords coupés et 7 languettes hors des faces", () => {
  for (const wide of [true, false]) {
    const { folds, cuts, tabs } = netEdges(wide);
    assert.deepEqual([folds.length, cuts.length, tabs.length], [5, 14, 7]);
    for (const { place, other, from, to } of folds) { // un pli reste commun aux deux faces
      for (const t of [0.3, 1]) near([from, to].map((p) => unfold(p, place, t, wide)), [from, to].map((p) => unfold(p, other, t, wide)));
    }
    for (const tab of tabs) {
      const centre = unfold(PLACES[tab.place], tab.place, 1, wide);
      const outline = tabOutline(tab, 1, wide);
      for (const p of [outline[1], outline[2]]) {
        assert.ok(Math.max(Math.abs(p[0] - centre[0]), Math.abs(p[1] - centre[1])) > 1.2);
      }
    }
  }
});

test("le repère choisi est à moins de 63° de la vue, et la rotation s'interpole", () => {
  const rng = new Rng(31);
  for (let trial = 0; trial < 200; trial++) {
    const view = randomRotation(rng);
    const m = multiply(view, bestFrame(view));
    const angle = Math.acos((m[0][0] + m[1][1] + m[2][2] - 1) / 2) * (180 / Math.PI);
    assert.ok(angle < 63);
    near(scaleRotation(m, 1), m, 1e-6);
    near(scaleRotation(m, 0), IDENTITY);
  }
  assert.equal(faceOf([0, -1, 0]), 3);
});
