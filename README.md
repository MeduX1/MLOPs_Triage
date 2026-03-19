# 🏥 Mediscan MLOps: Auto-Triage & Human-in-the-Loop Pipeline

An end-to-end Machine Learning Operations (MLOps) pipeline designed to automate hospital triage using a Random Forest classifier. This project moves beyond static model training by implementing a production-ready REST API, a persistent telemetry database, and a Human-in-the-Loop (HITL) feedback architecture to capture data drift and human ground-truth corrections.

## ⚙️ Enterprise Architecture

1. **The ML Engine (Scikit-Learn):** A probabilistic classification model trained on noisy, real-world patient data (Pain, Heart Rate, Age, Temperature) to predict Triage Priority (Routine, Urgent, Critical).
2. **The Inference API (FastAPI):** A high-performance, Pydantic-validated REST API that loads the `.pkl` artifact into memory to serve real-time predictions with millisecond latency.
3. **The Telemetry Vault (SQLite & SQLAlchemy):** A relational database that silently logs every single patient payload and AI prediction for medical auditing.
4. **The HITL Feedback Loop:** A dedicated endpoint (`/correct_triage`) allowing human doctors to override the AI. This permanently captures edge-case failures to generate a "Golden Dataset" for future retraining.
5. **The Watchtower (Monitoring):** A live telemetry endpoint (`/metrics`) that calculates real-time accuracy decay and triggers automated system warnings if the error rate exceeds 5%.

## 🛠️ Tech Stack
* **API Framework:** FastAPI, Uvicorn, Pydantic (V2)
* **Machine Learning:** Scikit-Learn, Pandas, NumPy, Joblib
* **Database & ORM:** SQLite, SQLAlchemy
* **Architecture Patterns:** MLOps, Human-in-the-Loop (HITL), Model Telemetry

## 🚀 How to Run Locally

1. **Clone and Install dependencies:**
   ```bash
   pip install -r requirements.txt
