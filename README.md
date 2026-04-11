# Housing Price Prediction — End-to-End ML System

An end-to-end machine learning system for predicting US housing prices, built with production ML engineering practices. Includes a full training pipeline, REST API, interactive dashboard, and automated cloud deployment on AWS.

Link: http://housing-alb-427471417.us-east-2.elb.amazonaws.com/dashboard/

---

## Dashboard

![Predictions vs Actuals](assets/dashboard_predictions.png)
![Yearly Trend](assets/dashboard_trend.png)

**Model performance on holdout set (2022+, unseen during training):**

| Metric | Value |
|---|---|
| MAE | $46,326 |
| RMSE | $104,786 |
| Avg % Error | 8.54% |

---

## Architecture

```
Raw Data
   │
   ▼
Load (time-based split)
   │  train < 2020 │ eval 2020–21 │ holdout ≥ 2022
   ▼
Preprocess
   │  city normalization, deduplication, outlier removal
   ▼
Feature Engineering
   │  date features, frequency encoding (zipcode), target encoding (city)
   ▼
Train / Tune ──────────────────────────► MLflow Experiment Tracking
   │  XGBoost baseline + Optuna HPO (15 trials)
   ▼
Evaluate → Save Model + Encoders (S3)
   │
   ├──► Batch Inference (monthly holdout predictions)
   │
   └──► FastAPI ──► Streamlit Dashboard
           │
           └──► AWS ECS Fargate (containerized, ALB-routed)
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| ML | XGBoost, scikit-learn, Optuna, MLflow |
| Data | pandas, NumPy, Great Expectations, Evidently |
| API | FastAPI, uvicorn |
| Dashboard | Streamlit, Plotly |
| Cloud | AWS S3, ECR, ECS Fargate, ALB |
| CI/CD | GitHub Actions, Docker |
| Testing | pytest (unit, integration, smoke) |

---

## Key Engineering Decisions

**Data leakage prevention** — time-based splits instead of random; encoders fitted exclusively on training data and persisted as artifacts; leakage-prone columns dropped before training; schema alignment enforced between train, eval, and inference.

**Encoder persistence** — frequency and target encoders saved as pickle files during training and loaded at inference time, ensuring identical transformations across environments.

**Hyperparameter tuning** — Optuna TPE search across 9 XGBoost parameters (n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, gamma, reg_alpha, reg_lambda). Each trial logged as a nested MLflow run; best model retrained and saved to S3.

**Modular pipeline** — each stage (load, preprocess, feature engineering, train, tune, eval, inference, batch) runs independently with configurable I/O paths, enabling isolated testing and partial re-runs.

**Cloud-native deployment** — two containerized services (API + dashboard) deployed to ECS Fargate behind an Application Load Balancer. Task definitions rendered from templates at deploy time using GitHub Secrets; no credentials or infrastructure identifiers in source.

---

## Project Structure

```
src/
├── feature_pipeline/
│   ├── load.py                 # time-aware data splitting
│   ├── preprocess.py           # cleaning and normalization
│   └── feature_engineering.py # encoding and date features
├── training_pipeline/
│   ├── train.py                # baseline XGBoost training
│   ├── tune.py                 # Optuna HPO with MLflow
│   └── eval.py                 # metrics and evaluation
├── inference_pipeline/
│   └── inference.py            # production inference with saved encoders
├── batch/
│   └── run_monthly.py          # monthly batch predictions
└── api/
    └── main.py                 # FastAPI service

app.py                          # Streamlit dashboard
```

---

## Running Locally

**Install dependencies**
```bash
uv sync
```

**Run the full pipeline**
```bash
python src/feature_pipeline/load.py
python -m src.feature_pipeline.preprocess
python -m src.feature_pipeline.feature_engineering
python src/training_pipeline/train.py
python src/training_pipeline/tune.py
python src/training_pipeline/eval.py
```

**Start the API**
```bash
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

**Start the dashboard**
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

**Run tests**
```bash
pytest -v
```

---

## CI/CD

On every push to `main`, GitHub Actions:
1. Builds and pushes Docker images for both services to Amazon ECR
2. Renders ECS task definitions from templates using repository secrets
3. Registers the new task definitions with ECS
4. Deploys both services to ECS Fargate via `update-service`

---

## Author

[lambdaah](https://github.com/lambdaah)
