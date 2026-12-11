/*
 * XoNet — moteur d'inférence dans le navigateur.
 *
 * Reproduit à l'identique la prédiction scikit-learn des pipelines XoNet :
 *   TfidfVectorizer (char_wb / word, sublinear_tf, l2) [+ FeatureUnion]
 *   -> CalibratedClassifierCV(LinearSVC, method="sigmoid", cv=3, ensemble)
 *   -> WeightedDecisionPipeline (poids de décision par classe)
 * Les paramètres sont exportés par tools/export_static_model.py.
 * La réponse a la même forme que POST /api/predict de app.py.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.XoNetEngine = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Caractères pour lesquels Python str.isspace() est vrai (str.split(), \s).
  var PY_WHITESPACE = new Set(
    '\t\n\u000b\u000c\r\u001c\u001d\u001e\u001f \u0085  ' +
    '           ' +
    '    　'
  );
  // Équivalent du \w Unicode de Python (lettres, chiffres, "_").
  // Les signes diacritiques combinants (catégorie M) n'en font pas partie.
  var WORD_CHAR = /[\p{L}\p{N}_]/u;

  var LABELS = {
    0: { name: 'Neutre', emoji: '😐', color: '#eab308' },
    1: { name: 'Négatif', emoji: '🙁', color: '#dc2626' },
    2: { name: 'Positif', emoji: '😊', color: '#16a34a' }
  };

  /** str.split() de Python, sur des points de code. */
  function pySplit(text) {
    var words = [];
    var current = '';
    for (var ch of text) {
      if (PY_WHITESPACE.has(ch)) {
        if (current) { words.push(current); current = ''; }
      } else {
        current += ch;
      }
    }
    if (current) words.push(current);
    return words;
  }

  /** str.strip() de Python. */
  function pyStrip(text) {
    var chars = Array.from(text);
    var start = 0;
    var end = chars.length;
    while (start < end && PY_WHITESPACE.has(chars[start])) start++;
    while (end > start && PY_WHITESPACE.has(chars[end - 1])) end--;
    return chars.slice(start, end).join('');
  }

  /** TfidfVectorizer._char_wb_ngrams */
  function charWbNgrams(text, minN, maxN) {
    var ngrams = [];
    var words = pySplit(text);
    for (var wi = 0; wi < words.length; wi++) {
      var w = Array.from(' ' + words[wi] + ' ');
      var wLen = w.length;
      for (var n = minN; n <= maxN; n++) {
        var offset = 0;
        ngrams.push(w.slice(offset, offset + n).join(''));
        while (offset + n < wLen) {
          offset += 1;
          ngrams.push(w.slice(offset, offset + n).join(''));
        }
        if (offset === 0) break; // mot court compté une seule fois
      }
    }
    return ngrams;
  }

  /** token_pattern r"(?u)\b\w\w+\b" : suites maximales d'au moins 2 caractères de mot. */
  function wordTokens(text) {
    var tokens = [];
    var current = '';
    var length = 0;
    for (var ch of text) {
      if (WORD_CHAR.test(ch)) {
        current += ch;
        length += 1;
      } else {
        if (length >= 2) tokens.push(current);
        current = '';
        length = 0;
      }
    }
    if (length >= 2) tokens.push(current);
    return tokens;
  }

  /** TfidfVectorizer._word_ngrams (sans mots vides). */
  function wordNgrams(tokens, minN, maxN) {
    if (maxN === 1) return tokens.slice();
    var out;
    if (minN === 1) {
      out = tokens.slice();
      minN += 1;
    } else {
      out = [];
    }
    var nTok = tokens.length;
    var upper = Math.min(maxN + 1, nTok + 1);
    for (var n = minN; n < upper; n++) {
      for (var i = 0; i < nTok - n + 1; i++) {
        out.push(tokens.slice(i, i + n).join(' '));
      }
    }
    return out;
  }

  function analyze(vec, text) {
    if (vec.analyzer === 'char_wb') {
      return charWbNgrams(text, vec.ngram_range[0], vec.ngram_range[1]);
    }
    return wordNgrams(wordTokens(text), vec.ngram_range[0], vec.ngram_range[1]);
  }

  /** Vecteur TF-IDF creux : [indices globaux], [valeurs] (sublinear_tf + idf + norme l2). */
  function tfidf(vec, text) {
    var counts = new Map();
    var terms = analyze(vec, text);
    for (var i = 0; i < terms.length; i++) {
      var idx = vec.vocab.get(terms[i]);
      if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
    }
    var indices = [];
    var values = [];
    var sumSq = 0;
    counts.forEach(function (count, idx) {
      var v = (Math.log(count) + 1) * vec.idf[idx];
      indices.push(vec.offset + idx);
      values.push(v);
      sumSq += v * v;
    });
    if (sumSq > 0) {
      var norm = Math.sqrt(sumSq);
      for (var k = 0; k < values.length; k++) values[k] /= norm;
    }
    return { indices: indices, values: values };
  }

  /** Probabilités pondérées, comme WeightedDecisionPipeline.predict_proba. */
  function predictProba(model, text) {
    var nFolds = model.folds.length;
    var nClasses = model.classes.length;
    var stride = nFolds * nClasses;
    var scores = new Float64Array(stride);
    for (var f = 0; f < nFolds; f++) {
      for (var c = 0; c < nClasses; c++) scores[f * nClasses + c] = model.folds[f].intercept[c];
    }
    for (var v = 0; v < model.vectorizers.length; v++) {
      var x = tfidf(model.vectorizers[v], text);
      for (var i = 0; i < x.indices.length; i++) {
        var base = x.indices[i] * stride;
        var val = x.values[i];
        for (var s = 0; s < stride; s++) scores[s] += val * model.coef[base + s];
      }
    }
    var mean = new Float64Array(nClasses);
    for (f = 0; f < nFolds; f++) {
      var fold = model.folds[f];
      var proba = new Float64Array(nClasses);
      var denom = 0;
      for (c = 0; c < nClasses; c++) {
        var t = scores[f * nClasses + c];
        proba[c] = 1 / (1 + Math.exp(fold.a[c] * t + fold.b[c]));
        denom += proba[c];
      }
      for (c = 0; c < nClasses; c++) {
        var p = denom !== 0 ? proba[c] / denom : 1 / nClasses;
        if (p > 1 && p <= 1 + 1e-5) p = 1;
        mean[c] += p;
      }
    }
    for (c = 0; c < nClasses; c++) mean[c] /= nFolds;

    var w = model.decision_weights;
    if (w && w.length === nClasses) {
      var weighted = new Float64Array(nClasses);
      var total = 0;
      for (c = 0; c < nClasses; c++) { weighted[c] = mean[c] * w[c]; total += weighted[c]; }
      if (total > 0) {
        for (c = 0; c < nClasses; c++) weighted[c] /= total;
        return Array.from(weighted);
      }
    }
    return Array.from(mean);
  }

  /** Même réponse que POST /api/predict (app.py). */
  function predict(model, rawText) {
    var text = pyStrip(String(rawText == null ? '' : rawText));
    if (!text) {
      throw new Error('Veuillez fournir un texte en fon.');
    }
    var probs = predictProba(model, text);
    var best = 0;
    for (var c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
    var label = model.classes[best];
    var info = LABELS[label] || LABELS[0];
    return {
      text: text,
      label_id: label,
      sentiment: info.name,
      emoji: info.emoji,
      color: info.color,
      confidence: probs[best],
      probabilities: { 'Neutre': probs[0], 'Négatif': probs[1], 'Positif': probs[2] },
      model_key: model.key,
      model_label: model.label
    };
  }

  function defaultFetchText(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error('Téléchargement impossible : ' + url);
      return r.text();
    });
  }

  function defaultFetchBuffer(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error('Téléchargement impossible : ' + url);
      return r.arrayBuffer();
    });
  }

  /** Charge un modèle exporté depuis baseUrl (dossier contenant meta.json). */
  function loadModel(baseUrl, io) {
    io = io || {};
    var fetchText = io.fetchText || defaultFetchText;
    var fetchBuffer = io.fetchBuffer || defaultFetchBuffer;
    var prefix = baseUrl.replace(/\/?$/, '/');
    return fetchText(prefix + 'meta.json').then(function (metaText) {
      var meta = JSON.parse(metaText);
      var vecPromises = meta.vectorizers.map(function (vec) {
        return Promise.all([
          fetchText(prefix + vec.vocab),
          fetchBuffer(prefix + vec.idf)
        ]).then(function (parts) {
          var terms = parts[0].split('\n');
          if (terms.length !== vec.n_features) {
            throw new Error('Vocabulaire incomplet pour ' + vec.name);
          }
          var vocab = new Map();
          for (var i = 0; i < terms.length; i++) vocab.set(terms[i], i);
          return {
            name: vec.name,
            analyzer: vec.analyzer,
            ngram_range: vec.ngram_range,
            offset: vec.offset,
            vocab: vocab,
            idf: new Float32Array(parts[1])
          };
        });
      });
      return Promise.all([Promise.all(vecPromises), fetchBuffer(prefix + meta.coef)])
        .then(function (loaded) {
          var coef = new Float32Array(loaded[1]);
          var expected = meta.n_features * meta.n_folds * meta.classes.length;
          if (coef.length !== expected) throw new Error('Coefficients incomplets');
          return {
            key: meta.key,
            label: meta.label,
            classes: meta.classes,
            decision_weights: meta.decision_weights,
            folds: meta.folds,
            metrics: meta.metrics,
            vectorizers: loaded[0],
            coef: coef
          };
        });
    });
  }

  return {
    loadModel: loadModel,
    predict: predict,
    predictProba: predictProba,
    _internals: { pySplit: pySplit, pyStrip: pyStrip, charWbNgrams: charWbNgrams, wordTokens: wordTokens, wordNgrams: wordNgrams }
  };
}));
