# Support Ticket Intelligence System

Route an incoming consumer complaint to one of eight financial products, inspect its three most likely labels, and explore recurring themes across narratives. A Flask API logs predictions and supports CSV batches. Offline Python jobs train, cluster, export aggregate data, and evaluate drift-triggered replacements.

## Data and scope

The official CFPB CSV downloaded during development contained product labels, dates, and complaint IDs. The Bureau removed consumer narratives from its database in September 2026. To train on actual complaint text, this run used a pinned, third-party historical CSV of 30,000 CFPB records. Its SHA-256 is `eab4cb4e6cb3069b39c2a4fb5d4c27346b6c6196b97906f3b6e495f7c25fea3b`. The archived sample's upstream selection method is unknown. [CFPB database](https://www.consumerfinance.gov/data-research/consumer-complaints/) · [release notes](https://cfpb.github.io/api/ccdb/release-notes.html) · [archived snapshot](https://huggingface.co/datasets/Laveshh-18/customer-complaints/tree/ad60700d8ff9ec0bc9fe5503aad85d242aecf48a)

Ingestion normalizes whitespace around values, removes missing fields and invalid dates, and deduplicates IDs and exact narratives. After cleaning, the eight largest products were retained and each capped at 450 randomly sampled complaints. This keeps the portfolio run modest, gives rare labels representation, and changes the observed category mix. This cohort contains 3,205 complaints received from March 2015 through October 2023. Charts and volume exports describe this sampled cohort.

## Architecture

```mermaid
flowchart LR
    CSV[Historical CFPB CSV] --> I[Ingestion] --> DB[(Tickets)]
    DB --> T[Stratified training and evaluation] --> M[Versioned pipeline]
    DB --> C[K-Means] --> K[(Clusters)]
    M --> A[Flask API] --> P[(Prediction log)]
    P --> D[Drift monitor]
    D --> R[Flagged retraining]
    DB --> R
    R -->|Strict holdout improvement| M
    K --> E[Power BI exports]
    DB --> E
    P --> E
```

## Repository tree

```text
support-ticket-intelligence/
├── .github/workflows/ci.yml
├── data/{raw,processed}/       # local SQLite database lives in data/
├── notebooks/eda.ipynb
├── src/
│   ├── ingestion.py, features.py, baseline.py, train.py
│   ├── clustering.py, artifacts.py, predict.py, api.py
│   └── monitor.py, retrain.py, export.py, common.py, postgres.py
├── models/ACTIVE
├── models/<version>/{<version>.joblib,metrics.json,model_card.md}
├── reports/{figures,powerbi}/
├── reports/{themes.csv,theme_names.json,silhouette.json}
├── tests/{test_system.py,test_operations.py}
├── config.yaml, requirements.txt, .flake8
└── Dockerfile, docker-compose.yml, README.md
```

## Reproduce the run

From a fresh checkout with Python 3.13, run the following in PowerShell. The initial SQLite run downloads the pinned archive. Configuration lives in `config.yaml` using JSON-compatible YAML syntax. For repeatable numerical behavior, the validation run limited numerical libraries to one thread.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -m src.ingestion
python -m nbconvert --execute --to notebook --inplace notebooks/eda.ipynb
python -m src.train
python -m src.clustering
python -m src.export --replay-holdout
python -m src.monitor
python -m src.retrain
python -m flake8 src tests
python -m pytest -q
waitress-serve --listen=127.0.0.1:8000 --call src.api:create_app
```

For Linux, activate with `source .venv/bin/activate` and set the three thread variables with `export`. A trained bundle is included, so serving can start before training. Use bootstrap training once per initial deployment. After importing newly verified CFPB-format labels via `python -m src.ingestion --csv new_labels.csv`, run monitoring and retraining. A full window uses the latest 200 predictions for the active version. A base-two Jensen-Shannon divergence above 0.10 raises a persistent flag. Retraining keeps the original holdout IDs out of every fit and compares both models on that same holdout. The old version remains available. Restart workers after promotion to load the new version.

### API examples

Run these curl examples in a POSIX shell. For PowerShell, use `Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType application/json -Body '{"text":"My student loan payment was applied twice."}'`. Batch input is UTF-8 CSV with a text column, up to 1,000 rows and 2 MiB.

```sh
curl -s http://localhost:8000/health
curl -s -H 'Content-Type: application/json' -d '{"text":"My student loan payment was applied twice."}' http://localhost:8000/predict
printf 'text\nMy credit report contains an account I never opened.\n' > batch.csv
curl -s -F 'file=@batch.csv' http://localhost:8000/batch
```

### Containers

Run `docker build -t support-ticket-intelligence .`. Set `TICKETS_PASSWORD` in your environment and run `docker compose up --build -d`. Compose starts a persistent PostgreSQL service and the API on localhost port 8000. To initialize the analysis tables in that database, run `docker compose exec api python -m src.ingestion` followed by `docker compose exec api python -m src.clustering`. Run monitor, export, and retrain inside the API container to use its database. Standalone development uses SQLite. The compose mount shares versioned models with the host. A native PostgreSQL 16 smoke test imported 3,205 tickets, loaded the model, served a prediction, and read the monitoring window. The Docker CLI was unavailable on the development host, so the image build and Compose startup remain unverified.

## Classification results

Seed 42 produced 2,564 training rows and a 641-row stratified holdout. All pipelines used the same shuffled stratified five folds within training. Each fold learned its own TF-IDF vocabulary. The strongest challenger by mean macro-F1 was tuned with GridSearchCV. Promotion from baseline required an absolute gain of at least 0.0100 in training CV macro-F1.

| Candidate | CV macro-F1 mean | Fold SD |
|---|---:|---:|
| Multinomial Naive Bayes | 0.6459 | 0.0153 |
| Logistic Regression | 0.6828 | 0.0242 |
| Random Forest | 0.6357 | 0.0163 |
| Gradient Boosting | 0.5783 | 0.0110 |

The best logistic regularization setting was C = 1. Its tuned CV score of 0.6828 cleared the margin by gaining 0.0369 over the baseline.

| Holdout model | Macro-F1 | Accuracy |
|---|---:|---:|
| Naive Bayes | 0.6618 | 0.7488 |
| Logistic Regression | 0.7035 | 0.7504 |

| Product | Final precision | Final recall | Holdout count |
|---|---:|---:|---:|
| Checking or savings account | .808 | .889 | 90 |
| Credit card | .286 | .364 | 11 |
| Credit card or prepaid card | .769 | .778 | 90 |
| Credit reporting or other personal consumer reports | .561 | .611 | 90 |
| Credit reporting, credit repair services, or other personal consumer reports | .519 | .467 | 90 |
| Debt collection | .831 | .767 | 90 |
| Student loan | .955 | .933 | 90 |
| Vehicle loan or lease | .885 | .856 | 90 |

Both label-ordered confusion matrices, per-class baseline and final precision/recall, full-precision metrics, and reserved IDs are in `models/<version>/metrics.json`. In each matrix, rows index true labels and columns index predicted labels. `models/ACTIVE` identifies the deployed bundle.

## Themes

K-Means used TF-IDF over all sampled narratives and ignored product labels. Seven clusters gave the highest mean cosine silhouette (0.0291) across k = 3–7 on a fixed 1,000-row sample. Themes overlap substantially. Names interpret the ten highest-weight centroid terms, which are recorded in `reports/themes.csv`.

| Theme | Tickets |
|---|---:|
| Debt collection and validation | 574 |
| Bank accounts and card transactions | 856 |
| Disputes over unverified credit items | 73 |
| Consumer privacy and reporting rights | 99 |
| Late payments and vehicle financing | 624 |
| Student loan repayment and servicing | 390 |
| Credit report errors and identity theft | 589 |

## Power BI

In Power BI Desktop, choose **Get data → Text/CSV** for each file in `reports/powerbi/`. Plot month against complaint count with product as the legend, compare cluster counts by name, and chart prediction counts by confidence bin and model version. The supplied confidence CSV summarizes a one-time offline replay of 641 holdout tickets. For operational refreshes, run `python -m src.export` against the serving database. The optional replay command appends prediction logs each time it runs and is intended for an isolated demonstration database.

## Limitations

Historical wording overlaps across product taxonomy revisions. The smallest credit-card class has only 11 holdout examples. Public complaint selection and class caps limit generalization to live traffic. A random split measures in-cohort performance and can share near-duplicate wording across partitions. Confidence values have not been calibrated. Monitoring detects changes in predicted mix, which can reflect demand shifts or classification errors. Incident review still requires verified outcomes. Reusing the same holdout for repeated promotions can overfit the promotion decision. The API is configured for local use and would need deployment-specific access control before external exposure.

## Verification

All 13 pytest cases passed and flake8 reported no violations. The saved model returned HTTP 200 for single and batch requests. The category-volume and theme exports each sum to 3,205 tickets. Confidence bins sum to 641 logged predictions. A holdout replay produced divergence 0.00181. In a disposable SQLite database, 200 identical inputs produced divergence 0.69308, triggered retraining and retained the incumbent. The next retraining invocation found no pending flag.
