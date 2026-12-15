# Vehicle Safety Early-Warning System

> An end-to-end machine learning system that detects emerging vehicle safety defects from public complaint data and predicts which vehicle-component issues will lead to a recall.

**Target roles:** ML Engineer · Data Scientist
**Timeline:** 14 days
**Status:** Planning

---

## 1. Problem Statement

The US National Highway Traffic Safety Administration (NHTSA) collects consumer complaints about vehicle defects. Recalls usually come **months after** complaints start piling up. The questions this project answers:

1. **Detection (Data Science):** Can we detect statistically significant spikes in complaints for a make / model / component *before* a recall is issued?
2. **Prediction (ML):** Given complaint activity for a vehicle-component pair, what is the probability it leads to a recall in the next N months?
3. **Prioritization:** Can we rank vehicle-component pairs so an analyst who can only review *k* cases per month catches as many future recalls as possible, with an explanation of why each was flagged?

**Why it matters:** Earlier detection of defects means fewer crashes and cheaper fixes. The recall history is a **real ground truth** for honestly backtesting every claim.

---

## 2. Datasets

All data is public and free, from NHTSA's Office of Defects Investigation (ODI). Source index: https://www.nhtsa.gov/nhtsa-datasets-and-apis

| Dataset | Content | Used for | Format |
|---|---|---|---|
| **Complaints** | Consumer complaints: make, model, year, component, date, crash/fire/injury/death flags, free-text narrative | Core signal, ML features (counts + text features) | Bulk flat file (tab-delimited) |
| **Recalls** | Recall campaigns: affected vehicles, component, dates, defect summary, consequence, remedy | Labels (ground truth) | Bulk flat file |
| **Investigations** | ODI defect investigations (PE, EA, RQ) with dates and summaries | Extra labels / features | Bulk flat file |
| **Manufacturer Communications (TSBs)** | Technical service bulletins | Leading-indicator feature | Bulk flat file |
| **vPIC API** | VIN decoding, make/model normalization | Entity cleaning | REST API |
| **NCAP Ratings** (optional) | Crash-test star ratings | Vehicle-level features | CSV (`data/ratings/`) |

**Verify before building:** record counts, file schemas (each flat file ships with a field-description document), and the date range covered. Write the actual numbers into this file after ingestion; don't quote numbers you haven't measured.

### Known data challenges (this is where the real work is)
- **Messy entities:** make/model spelling variants (e.g. "F150" vs "F-150") need normalization.
- **Multi-label components:** one complaint can list several components (e.g. `"SERVICE BRAKES, HYDRAULIC:ELECTRICAL SYSTEM"`).
- **Label linking:** complaints are not directly linked to recalls. You must match them on make + model + year + component + time window. **This is the hardest and most important design decision.**
- **Reporting bias:** complaint volume depends on fleet size and media coverage, not just defect rate. Normalize where possible.
- **Post-recall contamination:** complaints spike *after* a recall is announced. Using them as features = data leakage.

---

## 3. System Architecture

```
                ┌────────────────────────────────────────────┐
                │              Data Ingestion (ETL)           │
                │  NHTSA flat files → clean → DuckDB/Postgres │
                └───────────────────────┬────────────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │  Feature pipeline (as-of)     │
                         │  monthly panel per            │
                         │  (make, model, year, comp.)   │
                         └──────┬──────────────┬────────┘
                                │              │
                     ┌──────────▼───┐   ┌──────▼────────┐
                     │ Signal       │   │ Recall        │
                     │ Detection    │──▶│ Prediction    │
                     │ (stats)      │   │ (ML model)    │
                     └──────┬───────┘   └──────┬────────┘
                            │                  │   MLflow registry
                            └────────┬─────────┘
                                     ▼
                     FastAPI (/predict, /explain, /signals)
                                     ▼
                  Streamlit dashboard  ·  Evidently drift reports
```

---

## 4. Components in Detail

### 4.1 Data Engineering
- Download + incremental refresh of NHTSA files (scheduled job).
- Cleaning: date parsing, make/model normalization, splitting multi-component fields.
- **Schema:** `complaints`, `recalls`, `investigations`, `tsbs`, `vehicles`, `complaint_components`, `features_monthly`.
- Data validation with **Pandera** (schema, nulls, value ranges).
- **DuckDB** for fast local analytics; Postgres optional.

### 4.2 Data Science: Signal Detection
- Aggregate complaints into a monthly time series per (make, model, year, component).
- Methods (implement at least two and compare them):
  - **Poisson / negative-binomial baseline:** flag months where observed counts far exceed expected counts.
  - **CUSUM** (cumulative sum) change-point detection.
  - **Disproportionality (PRR, proportional reporting ratio):** is this component over-represented for this model compared with all others?
- **Backtest:** for every historical recall, did the detector fire before the recall date? Report:
  - Detection rate (% of recalls caught)
  - Median lead time (months before recall)
  - False alarms per month
- EDA notebook: trends, seasonality, severity breakdown, top components.

### 4.3 ML Engineering: Recall Prediction Model
- **Unit of prediction:** (vehicle-component pair, month) → P(recall within next 6 months).
- **Features (all computed as-of the prediction month):**
  - Complaint counts, growth rates, rolling windows (3/6/12 months)
  - Severity flags (crash, fire, injury, death) and their rates
  - Signal-detector outputs (Poisson excess, CUSUM state, PRR)
  - TSB activity, open investigations
  - Vehicle age, fleet-size proxy, NCAP ratings
  - **Narrative text features:** TF-IDF on complaint text → reduced with truncated SVD, or keyword flags (e.g. "stall", "fire", "airbag")
- **Models:** logistic regression baseline → LightGBM/XGBoost → (optional) survival model (time-to-recall, e.g. Cox or discrete-time hazard) as a comparison.
- **Validation:** strict **time-based split** (train ≤ year T, test > T), plus rolling-origin backtest; use only data available *as of* each prediction month.
- **Class imbalance:** most pairs never get recalled; use class weights / threshold tuning, not random oversampling across time.
- **Metrics:** PR-AUC (precision-recall area under curve), precision@k, recall@k, calibration curve + Brier score.
- **Baselines to beat (tuned fairly):** "rank by complaint count", "rank by signal detector score", logistic regression.
- **Explainability:** SHAP values (why did the model flag this?).
- **Ablations:** with vs. without text features; with vs. without signal-detector features; with vs. without investigation/TSB features.

### 4.4 MLOps
- **MLflow:** experiment tracking + model registry.
- **FastAPI** serving endpoint (`/predict`, `/explain`, `/signals`).
- **Evidently:** data and prediction drift reports on each new monthly batch.
- Retraining pipeline triggered by drift or schedule.
- **Docker Compose:** API, MLflow, dashboard.
- **CI (GitHub Actions):** tests + a fast model-quality check that fails if PR-AUC on a frozen holdout drops below a threshold.

### 4.5 Dashboard
- Streamlit: current top-k risk ranking, per-pair complaint time series with detector flags, SHAP explanation per prediction, backtest results.

---

## 5. Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Data | DuckDB, Pandas/Polars, Pandera, (Postgres) |
| Stats / DS | statsmodels, scipy, ruptures (change-points) |
| ML | scikit-learn, LightGBM / XGBoost, lifelines (survival, optional), SHAP |
| MLOps | MLflow, Evidently, FastAPI, Docker |
| UI | Streamlit |
| Testing / CI | pytest, GitHub Actions |

---

## 6. Complexity Assessment

| Area | Difficulty | Why |
|---|---|---|
| Data ingestion & cleaning | ★★★☆☆ | Large messy flat files, entity normalization |
| **Complaint → recall label linking** | ★★★★★ | No direct link; defines the whole ML problem |
| Signal detection + backtest | ★★★★☆ | Statistical rigour, honest backtesting |
| Feature pipeline (as-of correctness) | ★★★★☆ | Point-in-time joins, leakage control |
| Recall prediction model | ★★★★☆ | Imbalance, time-based validation, calibration |
| MLOps (registry, serving, drift) | ★★★☆☆ | Mostly integration work |
| Dashboard & deployment | ★★☆☆☆ | Standard |

**Overall: Advanced.** An end-to-end ML project covering data engineering, statistics, modelling and MLOps.

---

## 7. Skills Covered (by role)

| Data Scientist | ML Engineer |
|---|---|
| EDA on large real dataset | Point-in-time feature pipelines |
| Time-series anomaly / change-point detection | Gradient boosting + text features |
| Hypothesis testing, disproportionality stats | Time-based validation, leakage control |
| Backtesting methodology | Imbalanced learning, calibration |
| Explainability (SHAP) | MLflow registry, FastAPI serving |
| Communicating findings | Drift monitoring, retraining, Docker, CI |

---

## 8. 14-Day Plan

| Day | Milestone |
|---|---|
| 1–2 | Repo + environment; ingest all NHTSA data; data validation |
| 3 | EDA notebook; entity normalization; **define complaint→recall label linking** |
| 4–5 | Signal detection (2+ methods) + backtest results |
| 6–7 | As-of feature pipeline; baselines + logistic regression; time-based validation; MLflow |
| 8–9 | LightGBM/XGBoost; text features; tuning; calibration |
| 10 | SHAP; ablations; error analysis |
| 11 | FastAPI serving; Evidently drift report; retraining script |
| 12 | Streamlit dashboard |
| 13 | Docker Compose; tests; CI model-quality gate |
| 14 | README with architecture diagram, results tables, demo video |

**Rule:** freeze the test period and label definition by day 3; don't change them after seeing results.

---

## 9. Repository Structure

```
vehicle-safety-ews/
├── docker-compose.yml
├── pyproject.toml
├── README.md
├── data/                  # raw/ and processed/ (git-ignored)
├── src/
│   ├── ingestion/         # download, parse, load
│   ├── cleaning/          # normalization, validation
│   ├── labels/            # complaint→recall linking
│   ├── signals/           # Poisson, CUSUM, PRR, backtest
│   ├── features/          # as-of feature pipeline
│   ├── models/            # train, evaluate, register
│   ├── serving/           # FastAPI app
│   └── monitoring/        # Evidently drift
├── notebooks/             # EDA, signal analysis, model analysis
├── ui/                    # Streamlit
├── tests/
└── .github/workflows/
```

---

## 10. Pitfalls to Avoid

1. **Leakage:** features must use only data available *before* the prediction date. Post-recall complaints must never leak into training. If PR-AUC looks amazing, suspect leakage first.
2. **Random train/test splits:** always split by time.
3. **Accuracy on imbalanced data:** meaningless here; use PR-AUC and precision@k.
4. **Weak baselines:** "rank by complaint count" is a strong, honest baseline; the model must beat it.
5. **Tuning on the test set:** use a separate validation period for hyperparameters and thresholds.
6. **Unverified numbers on the resume:** every number must come from your own eval output.
7. **Scope creep:** finish a working end-to-end slice first (days 1–9), then polish.

---

## 11. Resume Bullet Template

Fill in with **your measured results only**:

- Built an end-to-end vehicle-safety early-warning system on **[N]** NHTSA complaint records, detecting **[X]%** of historical recalls a median of **[M] months** before issuance (backtested, time-based split).
- Trained a LightGBM recall-risk model with point-in-time features (PR-AUC **[Y]** vs. **[B]** complaint-count baseline; precision@**[k]** of **[P]**), explained with SHAP.
- Deployed via FastAPI with MLflow model registry, Evidently drift monitoring and a CI model-quality gate.
