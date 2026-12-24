Training and API design
=======================

Data preparation
----------------

Normalize column names, validate measurements and quality ratings, ignore IDs,
remove duplicate feature vectors and omit conflicting labels. Group ratings
into low (0–4), middle (5–6), and high (7–10).

Leakage-safe model selection
----------------------------

Split original observations before fitting model components. Fit a
scikit-learn pipeline containing StandardScaler and a classifier within
stratified cross-validation. Compare Random Forest, Support Vector Machine,
Logistic Regression and Decision Tree with macro F1 on training folds.

Use class weights instead of the legacy pre-split SMOTE procedure.
Evaluate only the selected model on the untouched holdout, recording
accuracy, balanced accuracy, precision, recall and F1-score.

The historical notebook results are not validated holdout scores. Real
metrics require the original dataset. Synthetic fixture scores are for tests only.

Inference
---------

FastAPI loads a trusted fitted pipeline once at startup. Pydantic validates
eleven named measurements. The service returns a quality group and estimated
class probabilities. Invalid requests return HTTP 422; absent models return
HTTP 503. The service is a local educational demo, not a production service.

API endpoints
~~~~~~~~~~~~~

* GET /health: readiness status.
* POST /predict: eleven chemical measurements; returns predicted_quality,
  class_probabilities and model_name.
* GET /docs: Swagger UI.
* GET /openapi.json: machine-readable API specification.
