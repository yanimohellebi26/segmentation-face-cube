// Textes écrits par app.js, en français et en anglais. Les textes fixes sont dans index.html et
// en.html. tests/demo_textes.test.mjs vérifie que les deux langues restent alignées.

const plural = (n, one, many) => (Math.abs(n) < 2 ? one : many);

const fr = {
  locale: "fr-FR",
  noiseKey: "bruit", // nom du paramètre dans l'adresse
  // Place de chaque face sur la croix couchée, celle du patron des erreurs.
  where: { base: "centre", right: "droite", left: "gauche", up: "haut", down: "bas", back: "bout" },
  fold: "Replier le cube",
  unfold: "Déplier le cube",
  quarterTurn: "un quart de tour",
  thirdTurn: "un tiers de tour autour d'une diagonale",
  halfTurn: "un demi-tour",
  rotated: (n, turn, changed) => `Rotation ${n} sur 24, ${turn}. Aucun point ne bouge. `
    + `Étiquettes changées : ${changed} sur 6 à gauche, 0 à droite.`,
  shared: (classes) => "Ce cube est posé de travers : deux faces voisines penchent vers le même axe et portent la même "
    + `étiquette, leurs opposées aussi. Il ne reste que ${classes} étiquettes sur 6. PointNet se trompe davantage sur ces cubes.`,
  score: (errors, total, n) => `de points bien classés, ${errors} ${plural(n, "erreur", "erreurs")} sur ${total}`,
  waiting: "en attente de PointNet",
  outOf: (wrong, total) => `${wrong} sur ${total}`,
  altBefore: (list) => `Patron étiqueté avant la rotation (au centre, à droite, à gauche, en haut, en bas, au dos) : ${list}`,
  altAfter: (list) => `Patron étiqueté après la rotation (au centre, à droite, à gauche, en haut, en bas, au dos) : ${list}`,
  bench: (r) => `Précision moyenne : <strong>${r.mean}</strong> sur ${r.cubes} cubes `
    + `(n° ${r.first} à ${r.last}, bruit ${r.noise}). Médiane ${r.median}, pire cube ${r.worst}.`,
  loading: "Chargement de PointNet (6,7 Mo) et d'ONNX Runtime…",
  failed: "Le modèle n'a pas pu être chargé dans ce navigateur (WebAssembly requis). Les deux patrons du haut restent utilisables.",
  trainingNoise: "(entraînement)",
};

const en = {
  locale: "en-US",
  noiseKey: "noise",
  where: { base: "center", right: "right", left: "left", up: "top", down: "bottom", back: "end" },
  fold: "Fold the cube",
  unfold: "Unfold the cube",
  quarterTurn: "a quarter turn",
  thirdTurn: "a third of a turn around a diagonal",
  halfTurn: "a half turn",
  rotated: (n, turn, changed) => `Rotation ${n} of 24, ${turn}. No point moves. `
    + `Labels changed: ${changed} of 6 on the left, 0 on the right.`,
  shared: (classes) => "This cube sits at an angle: two neighboring faces lean toward the same axis and share a label, "
    + `and so do the faces opposite them. Only ${classes} of the 6 labels are left. PointNet makes more mistakes on these cubes.`,
  score: (errors, total, n) => `of points classified correctly, ${errors} ${n === 1 ? "error" : "errors"} out of ${total}`,
  waiting: "waiting for PointNet",
  outOf: (wrong, total) => `${wrong} of ${total}`,
  altBefore: (list) => `Net labeled before the rotation (center, right, left, top, bottom, back): ${list}`,
  altAfter: (list) => `Net labeled after the rotation (center, right, left, top, bottom, back): ${list}`,
  bench: (r) => `Mean accuracy: <strong>${r.mean}</strong> over ${r.cubes} cubes `
    + `(no. ${r.first} to ${r.last}, noise ${r.noise}). Median ${r.median}, worst cube ${r.worst}.`,
  loading: "Loading PointNet (6.7 MB) and ONNX Runtime…",
  failed: "The model could not be loaded in this browser (WebAssembly is required). The two nets at the top still work.",
  trainingNoise: "(training)",
};

export const TEXTS = { fr, en };

/** Lit le cube et le bruit dans l'adresse ; les deux noms du bruit sont compris dans les deux langues. */
export function parseHash(hash) {
  const params = new URLSearchParams(hash.replace(/^#/, ""));
  const seed = Number.parseInt(params.get("cube"), 10);
  const noise = Number.parseFloat(params.get(fr.noiseKey) ?? params.get(en.noiseKey));
  return {
    seed: Number.isFinite(seed) && seed >= 0 ? seed : null,
    noise: Number.isFinite(noise) && noise >= 0 && noise <= 0.08 ? noise : null,
  };
}
