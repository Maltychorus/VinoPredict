# VinoPredict

An educational wine-quality classifier with a reproducible scikit-learn
training workflow, FastAPI inference, OpenAPI documentation, Docker, and tests.

## Data and evaluation

The original WineQT.csv is **not included**. Supply a permitted copy of the
original dataset with eleven chemical measurements (see the API example) and
a numeric integer quality column. Column names may contain spaces or
underscores, pH is case-insensitive, and an optional ID column is ignored.
Comma- and semicolon-separated input are accepted.

The new training workflow:

1. Validates numeric data and removes incomplete rows, exact duplicate feature
   vectors and feature vectors with conflicting quality labels.
2. Maps ratings to **low** (0–4), **middle** (5–6), and **high** (7–10).
3. Splits into stratified training and untouched 20% holdout sets before fitting.
4. Fits StandardScaler inside each training CV fold. Compares class-balanced
   Random Forest, SVM, Logistic Regression, and Decision Tree classifiers.
   Class weights replace the legacy pre-split SMOTE step, so no synthetic
   observations enter the holdout. Selects hyperparameters and the winning
   model using training CV macro F1, not test accuracy.
5. Evaluates only the selected model on original held-out data, reporting
   accuracy, balanced accuracy, precision, recall and F1.

The prior notebook results are exploratory, not valid independent benchmarks.
Git history preserves old notebook versions; the archived HTML is NOT a
current accuracy claim. No real-dataset accuracy is claimed in this revision.
Tests use explicitly synthetic data.

## Local setup

Python 3.12 is used in CI and Docker.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-dev.txt

python -m vinopredict.train --data WineQT.csv --output artifacts/model.joblib
python -m uvicorn vinopredict.api:app --host 127.0.0.1 --port 8000
```

Training writes artifacts/model.joblib and artifacts/model.metrics.json.
Model and data files are ignored by Git. Use matching Python and model
dependency versions for training and serving; retrain if changing scikit-learn.

Open <http://127.0.0.1:8000/docs> for Swagger UI or
<http://127.0.0.1:8000/redoc> for ReDoc. API schema: /openapi.json.

### Example inference

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "fixed_acidity": 7.4, "volatile_acidity": 0.7, "citric_acid": 0.1,
    "residual_sugar": 1.9, "chlorides": 0.076, "free_sulfur_dioxide": 11,
    "total_sulfur_dioxide": 34, "density": 0.9978, "ph": 3.51,
    "sulphates": 0.56, "alcohol": 9.4
  }'
```

The response contains the predicted quality group, estimated class
probabilities and model name. Probabilities are model estimates, not
calibrated certainty or safety certification. Invalid inputs receive HTTP 422.
The health and prediction endpoints return HTTP 503 when a trained model is absent.

## Docker

After training with matching dependencies:

```bash
docker build -t vinopredict .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/artifacts:/models:ro" vinopredict
```

For Windows PowerShell use a quoted absolute host path for the volume mount.
The container runs as a non-root user and expects a readable trusted model
at /models/model.joblib (or set MODEL_PATH). No dataset or model is bundled.

## Tests and continuous integration

```bash
python -m pytest -q
python -m sphinx -W -b html . _build/html
```

Tests cover preparation, duplicate prevention, holdout isolation, artifact
creation, prediction, input validation, absent models, and the OpenAPI schema.
They use a **synthetic fixture**, never the real holdout dataset.
Exercise training without WineQT for development only:

```bash
python -m tests.fixture --output data/synthetic.csv
python -m vinopredict.train --data data/synthetic.csv --output artifacts/model.joblib --quick
```

Do not present these fixture metrics or artifacts as real performance.
GitHub Actions is configured to run pytest, build Sphinx docs, build
the Docker image and smoke-test containerized inference. It does not
deploy to a cloud account.

## Security and limitations

Only load joblib artifacts that you trained or explicitly trust: the format
can execute arbitrary code when deserialized. No model file uploads are accepted.
This is a local demonstration, not a production service: internet exposure
would require authentication, TLS, rate limits, monitoring and model governance.
Do not use wine-quality scores as safety or health assessments.
