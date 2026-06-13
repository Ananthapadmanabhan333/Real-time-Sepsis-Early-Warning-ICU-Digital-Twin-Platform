# SEPSYS-AI: Real-Time Sepsis Early Warning & ICU Digital Twin Platform

SEPSYS-AI is an advanced, production-grade AI platform designed to function as an intelligent ICU copilot and patient digital twin. It continuously monitors high-frequency physiological data streams to forecast sepsis, severe sepsis, septic shock, organ failure, and mortality risk before clinical deterioration becomes visible.

## Key Features

- **Continuous Prediction**: Predicts sepsis 6-48 hours prior to onset using Temporal Transformers and LSTM Networks.
- **Multi-task Organ Failure**: Simultaneously forecasts the probability of kidney, liver, respiratory, cardiovascular, and neurological failure.
- **ICU Digital Twin**: Simulates the effects of treatments (fluid resuscitation, vasopressors, antibiotics) using a counterfactual simulation engine to assess risk reduction.
- **Explainable AI (XAI)**: Integrated with SHAP and Captum (Integrated Gradients) for localized feature importance mapping.
- **Clinical LLM**: Generates clinical summaries and provides recommendations based on the Surviving Sepsis Campaign Guidelines via RAG.
- **Premium Real-Time Dashboard**: A modern React (Vite + TailwindCSS) dashboard for tracking live physiological inference streams.

## System Architecture

The project is structured as a monorepo containing:

- `/backend`: FastAPI application exposing predictive endpoints and LLM generation.
- `/frontend`: React + TypeScript UI for the live ICU monitoring dashboard.
- `/ml_engine`: PyTorch Lightning implementations of Temporal Transformers, LSTMs, and Multi-Modal Fusion networks.
- `/digital_twin`: Simulation engine evaluating heuristic state shifts.
- `/data_pipeline`: Automated mock physiological data generation and dataset pre-processing.
- `/deployment`: Dockerfiles and Kubernetes manifests for cloud deployment.
- `/research`: LaTeX drafts and MLOps tracking setups.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Backend API
The backend exposes high-performance endpoints `/sepsis`, `/mortality`, `/organ-failure`, and `/simulate` while loading the PyTorch ML models into memory.
```bash
cd backend
uvicorn main:app --reload
```

### 3. Start the Frontend Dashboard
The frontend continuously polls the backend to display real-time tensor inference visually.
```bash
cd frontend
npm install
npm run dev
```

### 4. Train the Models
Generate the mock dataset and train the Temporal Transformer using PyTorch Lightning and MLFlow.
```bash
python data_pipeline/ingest_mock.py
python ml_engine/training/train.py
```

## Contributing
Contributions are welcome. Please ensure that all pull requests pass the GitHub Actions CI pipeline and include appropriate PyTest coverage.
