# 📘 End-to-End MLOps Pipeline (Time-Series Forecasting)

*A Production-Grade Machine Learning System with CI/CD, Monitoring & Automated Retraining*

---

## 🎯 Project Overview

This project implements a **complete production MLOps pipeline** designed for high-availability and automated model lifecycle management. Specialized in **Time-Series Forecasting**, the system handles everything from automated data ingestion and drift detection to model versioning with **MLflow** and deployment via **Dockerized APIs**. 

This is not a notebook project; it is a **Systems Engineering** approach to machine learning.

### 🌟 Key Capabilities
- **📈 Forecasting Engine**: High-performance gradient boosting models (XGBoost/LightGBM) for predictive analytics.
- **🛡️ Drift Detection**: Automated monitoring of feature distributions (KS test) to identify data decay.
- **🔄 Automated Retraining**: Trigger-based retraining cycles that activate when performance drops or drift is detected.
- **📦 Model Registry**: Centralized tracking of experiments, parameters, and artifacts using **MLflow**.
- **🚀 Production API**: A scalable **FastAPI** service for real-time model serving.

---

## 🔷 System Architecture

```text
            ┌──────────────────────┐
            │   Data Sources       │
            └─────────┬────────────┘
                      ↓
            ┌──────────────────────┐
            │ Ingestion & Validation│
            └─────────┬────────────┘
                      ↓
            ┌──────────────────────┐
            │ Feature Engineering  │
            └─────────┬────────────┘
                      ↓
            ┌──────────────────────┐
            │ Model Training (MLflow)│
            └─────────┬────────────┘
                      ↓
        ┌──────────────────────────────┐
        │ CI/CD Pipeline (Dockerized)  │
        └─────────┬────────────────────┘
                  ↓
        ┌──────────────────────────────┐
        │ Monitoring & Drift Detection │
        └─────────┬────────────────────┘
                  ↓
        ┌──────────────────────────────┐
        │ Automated Retraining Loop    │
        └──────────────────────────────┘
```

---

## 🛠️ Technical Tech Stack

- **ML Frameworks**: `XGBoost`, `Scikit-learn`, `Pandas`.
- **MLOps Control**: `MLflow` (Tracking & Registry).
- **Deployment**: `FastAPI`, `Uvicorn`, `Docker`.
- **Monitoring**: `SciPy` (Kolmogorov-Smirnov test for drift), `Logging`.
- **Automation**: `GitHub Actions` style CI/CD patterns for containerized deployment.

---

## 📁 Repository Structure

```text
mlops-pipeline/
├── data/               # Ingestion, Schema Validation, Data Splitting
├── features/           # Serialized Feature Pipelines & Transformers
├── training/           # XGBoost training scripts + MLflow logging
├── api/                # FastAPI Production Inference Service
├── monitoring/         # Drift detection (PSI, KS Test) & Model Telemetry
├── ci_cd/              # Automation workflows and Docker configs
├── requirements.txt
└── README.md
```

---

## ⚙️ Quick Start

### 1. Model Training & Logging
```bash
python training/train.py
```

### 2. Start Inference API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 3. Run Drift Detection
```bash
python monitoring/drift.py
```

---

## 📊 Evaluation & Monitoring
The system logs critical MLOps metrics:
- **Model Health**: Latency, Throughput, and Error Rates.
- **Forecast Precision**: MAE, RMSE, and MAPE logged per version.
- **Stability**: Alerts triggered when feature drift exceeds the 0.05 p-value threshold.

---

## 📄 License
Open-source under the **MIT License**.

---
Developed with engineering excellence by [Mahnoor Amjad](https://github.com/Mahnooramjad05).
