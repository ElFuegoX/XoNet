// Compare xonet-engine.js with scikit-learn outputs written by make_reference.py.
// Usage: node parity_test.js <xonet-engine.js> <models dir> <reference dir>
const fs = require('fs');
const path = require('path');
const engine = require(process.argv[2]);
const modelsDir = process.argv[3];
const refDir = process.argv[4];
const io = {
  fetchText: (p) => Promise.resolve(fs.readFileSync(p, 'utf8')),
  fetchBuffer: (p) => { const b = fs.readFileSync(p); return Promise.resolve(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); },
};
(async () => {
  // 1. Analyzer parity (exact n-gram lists)
  const an = JSON.parse(fs.readFileSync(path.join(refDir, 'analyzers.json'), 'utf8'));
  const I = engine._internals;
  let charBad = 0, wordBad = 0, stripBad = 0;
  an.texts.forEach((t, i) => {
    const c = I.charWbNgrams(t, 2, 6), w = I.wordNgrams(I.wordTokens(t), 1, 5);
    if (JSON.stringify(c) !== JSON.stringify(an.char[i])) { charBad++; if (charBad < 3) console.log('char mismatch', JSON.stringify(t)); }
    if (JSON.stringify(w) !== JSON.stringify(an.word[i])) { wordBad++; if (wordBad < 3) console.log('word mismatch', JSON.stringify(t), w, an.word[i]); }
    if (I.pyStrip(t) !== an.strip[i]) { stripBad++; console.log('strip mismatch', JSON.stringify(t)); }
  });
  console.log(`analyzers: ${an.texts.length} texts, char mismatches=${charBad}, word mismatches=${wordBad}, strip mismatches=${stripBad}`);

  // 2. Probability / label parity
  const ref = JSON.parse(fs.readFileSync(path.join(refDir, 'python_reference.json'), 'utf8'));
  let failed = charBad + wordBad + stripBad;
  for (const key of Object.keys(ref.models)) {
    const t0 = Date.now();
    const model = await engine.loadModel(path.join(modelsDir, key), io);
    const loadMs = Date.now() - t0;
    const r = ref.models[key];
    let maxDiff = 0, labelMismatch = 0;
    const t1 = Date.now();
    ref.texts.forEach((t, i) => {
      const p = engine.predictProba(model, t);
      for (let c = 0; c < 3; c++) maxDiff = Math.max(maxDiff, Math.abs(p[c] - r.probs[i][c]));
      let best = 0; for (let c = 1; c < 3; c++) if (p[c] > p[best]) best = c;
      if (model.classes[best] !== r.labels[i]) { labelMismatch++; console.log('label mismatch', key, JSON.stringify(t), p, r.probs[i]); }
    });
    const perText = (Date.now() - t1) / ref.texts.length;
    console.log(`${key}: ${ref.texts.length} texts, label mismatches=${labelMismatch}, max |Δp|=${maxDiff.toExponential(2)}, load ${loadMs} ms, ${perText.toFixed(3)} ms/text`);
    if (labelMismatch > 0 || maxDiff > 1e-5) failed++;
    const demo = engine.predict(model, '  A ɖò ganji ');
    console.log('  predict("A ɖò ganji") ->', demo.sentiment, demo.confidence.toFixed(3), JSON.stringify(demo.probabilities));
  }
  console.log(failed ? 'PARITY FAILED' : 'PARITY OK');
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
