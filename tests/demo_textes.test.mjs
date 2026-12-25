// Les deux langues de la démo restent alignées : node --test tests/demo_textes.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { PLACES } from "../demo/patron.js";
import { TEXTS, parseHash } from "../demo/textes.js";

const page = (name) => readFileSync(new URL(`../demo/${name}`, import.meta.url), "utf8");
const fr = page("index.html");
const en = page("en.html");
const all = (html, pattern) => [...html.matchAll(pattern)].map((m) => m[1] ?? m[0]);

test("les textes d'app.js ont les mêmes clés et les mêmes types dans les deux langues", () => {
  assert.deepEqual(Object.keys(TEXTS.en), Object.keys(TEXTS.fr));
  for (const key of Object.keys(TEXTS.fr)) {
    assert.equal(typeof TEXTS.en[key], typeof TEXTS.fr[key], key);
    if (typeof TEXTS.fr[key] === "function") assert.equal(TEXTS.en[key].length, TEXTS.fr[key].length, key);
  }
  for (const texts of Object.values(TEXTS)) assert.deepEqual(Object.keys(texts.where), Object.keys(PLACES));
});

test("les deux pages ont la même structure", () => {
  assert.match(fr, /<html lang="fr">/);
  assert.match(en, /<html lang="en">/);
  assert.deepEqual(all(en, /<([a-z][a-z0-9]*)/g), all(fr, /<([a-z][a-z0-9]*)/g));
  assert.deepEqual(all(en, /\sid="([^"]+)"/g), all(fr, /\sid="([^"]+)"/g));
  assert.deepEqual(all(en, /\sclass="([^"]+)"/g), all(fr, /\sclass="([^"]+)"/g));
});

test("les deux pages donnent les mêmes chiffres", () => {
  const numbers = (html) => all(html.slice(html.indexOf("<main>")), /\d+(?:[.,]\d+)?/g)
    .map((n) => n.replace(",", ".")).sort();
  assert.deepEqual(numbers(en), numbers(fr));
});

test("chaque page mène à l'autre", () => {
  assert.match(fr, /id="lang"[^>]*href="en\.html"/);
  assert.match(en, /id="lang"[^>]*href="\.\/"/);
});

test("l'adresse d'un cube se lit dans les deux langues", () => {
  const expected = { seed: 12, noise: 0.05 };
  assert.deepEqual(parseHash("#cube=12&bruit=0.05"), expected);
  assert.deepEqual(parseHash("#cube=12&noise=0.05"), expected);
  assert.deepEqual(parseHash("#cube=0&noise=0"), { seed: 0, noise: 0 });
  assert.deepEqual(parseHash(""), { seed: null, noise: null });
  assert.deepEqual(parseHash("#cube=-3&noise=9"), { seed: null, noise: null });
});
