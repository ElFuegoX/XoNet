# XoNet — démo en ligne (GitHub Pages)

Cette branche contient la version statique de la démo XoNet, publiée sur
**https://elfuegox.github.io/XoNet/**. Le code du projet reste sur la branche `main`.

- L'interface est celle de `web/index.html`. Les appels à l'API Flask (`/api/models`,
  `/api/predict`) y sont remplacés par `xonet-engine.js`, qui exécute le modèle dans le
  navigateur : aucun texte n'est envoyé à un serveur, et la page ne se met jamais en veille.
- `xonet-engine.js` refait exactement le calcul de scikit-learn : TF-IDF (`char_wb` 2–6 et
  mots 1–5, `sublinear_tf`, norme l2) → `CalibratedClassifierCV(LinearSVC)` (calibration
  sigmoïde, 3 plis) → poids de décision de `WeightedDecisionPipeline`. Sa réponse a la même
  forme que `POST /api/predict`.
- Vérification : sur les 13 069 phrases du jeu de test et 30 cas limites (diacritiques
  combinants, emoji, espaces Unicode…), les prédictions JavaScript sont identiques à celles de
  scikit-learn : 0 étiquette différente, écart maximal de probabilité 2,6·10⁻⁸.

## Modèles

| Clé | Modèle | Accuracy (test) | F1 macro (test) | Téléchargement |
| :-- | :-- | :-: | :-: | :-: |
| `v3_tuned` (défaut) | SVM Hybride v3 (Char+Word), C = 0,5 | 75,33 % | 70,43 % | 10,1 Mo |
| `v2` | LinearSVC calibré v2 | 72,32 % | 66,64 % | 3,7 Mo |

Les fichiers `.joblib` ne sont pas versionnés : ces modèles ont été ré-entraînés depuis
`data/corpus_final.csv` avec le même découpage (graine 42), les mêmes hyperparamètres et les
poids de décision enregistrés dans `models/metrics_v3_tuned.json` et `models/metrics_v2.json`.
Les scores diffèrent de moins de 0,1 point de ceux du README (75,39 % / 70,51 % et
72,28 % / 66,59 %). La cause : `max_features` coupe le vocabulaire au milieu de n-grammes à
égalité de fréquence (13 080 gardés sur 27 132 pour les mots en v3, 562 sur 17 580 en v2), et
le tri qui les départage n'est pas stable d'une machine à l'autre.

Le modèle Soft Voting (v1) n'est pas inclus : son entraînement (Optuna sans graine, SMOTE,
Random Forest) ne se reproduit pas à l'identique.

## Régénérer les fichiers

Depuis la racine du dépôt (branche `main`), avec Python 3.12 et Node 22 :

```bash
pip install scikit-learn==1.10.0 numpy==2.5.5 pandas==3.1.2 joblib==1.6.0
SITE=/chemin/vers/cette/branche

python $SITE/tools/train_release_models.py --out build/models
python $SITE/tools/export_static_model.py --model build/models/sentiment_pipeline_v3_tuned.joblib \
    --key v3_tuned --label "SVM Hybride v3 (Char+Word)" --out $SITE/models \
    --x-test build/models/X_test.npy --y-test build/models/y_test.npy
python $SITE/tools/export_static_model.py --model build/models/sentiment_pipeline_v2.joblib \
    --key v2 --label "LinearSVC Calibré v2" --out $SITE/models \
    --x-test build/models/X_test.npy --y-test build/models/y_test.npy
python $SITE/tools/build_manifest.py $SITE/models

# Contrôle de parité JavaScript / scikit-learn
python $SITE/tools/make_reference.py --models build/models --out build/parity
node $SITE/tools/parity_test.js $SITE/xonet-engine.js $SITE/models build/parity
```

Les `.joblib` produits dans `build/models` fonctionnent aussi avec `app.py` : copiez-les dans
`models/` puis lancez `python app.py`.

## Contenu

```text
index.html            interface (web/index.html adaptée au mode statique)
xonet-engine.js       inférence dans le navigateur
models/index.json     liste des modèles affichée dans le sélecteur
models/<clé>/         meta.json, vocabulaires (.txt), idf (.f32), coefficients (.f32)
tools/                entraînement, export, contrôle de parité
```
