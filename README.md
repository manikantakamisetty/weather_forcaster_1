# AI Weather Forecaster

A full-stack weather forecasting application combining real-time observations and 3-day forecasts from `wttr.in` with machine learning models trained on multi-year historical hourly weather data from Open-Meteo.

## Architecture

- **ML Pipeline (`ml/`, `data/`)**:
  - Downloads multi-year hourly weather data from Open-Meteo Archive for 8 major Indian cities (`Delhi`, `Mumbai`, `Bengaluru`, `Chennai`, `Kolkata`, `Hyderabad`, `Pune`, `Ahmedabad`), including geographic coordinates (`latitude`, `longitude`, `elevation_m`) so models generalize worldwide.
  - Cleans missing timestamps and enforces physical bounds (`ml/preprocessing.py`).
  - Engineers strictly causal lag features (`1h` to `72h`), causal rolling windows, pressure/temperature tendencies, and cyclical time encodings (`ml/feature_engineering.py`) with chronological train/val/test splits and 24h boundary purge gaps to prevent data leakage.
  - Trains and compares baselines (`Persistence`, `LinearRegression` / `LogisticRegression`) against `RandomForest` and `XGBoost` for:
    1. Next 24-hour hourly temperature (`hourly_temp_model.joblib`)
    2. Tomorrow's maximum & minimum temperature (`tomorrow_tmax_model.joblib`, `tomorrow_tmin_model.joblib`)
    3. Tomorrow's rainfall likelihood (`rainfall_classifier.joblib`, $\ge 1.0\text{ mm}$ over next 24h)
- **Backend (`backend/`)**:
  - FastAPI server exposing `/api/health`, `/api/cities`, `/api/models/metadata`, and `/api/weather/{city}`.
  - Uses `wttr.in/{city}?format=j1` for real-time observations and 3-hourly API forecasts, plus Open-Meteo trailing past observations (`past_days=4`, truncated strictly to `<= current_hour`) to populate live lag features without training-serving skew.
  - Keeps `current_observation`, `api_forecast`, and `ai_prediction` strictly separated in the JSON response.
- **Frontend (`frontend/`)**:
  - React + Vite + Recharts responsive dashboard displaying current conditions, AI tomorrow outlook, and comparison charts (Actual anchor vs. AI 24h curve vs. `wttr.in` API forecast, plus humidity and rainfall trends).

## Setup & Execution

### 1. Python Environment & Dependencies
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
pip install pandas numpy scikit-learn xgboost matplotlib joblib
```

### 2. Run the ML Pipeline (Optional if `ml/models/*.joblib` are already present)
```powershell
python -m ml.data_collection
python -m ml.preprocessing
python -m ml.eda
python -m ml.train_temperature
python -m ml.train_rainfall
python -m ml.evaluate
```
Generated plots are saved to `data/processed/plots/` and metrics/manifests to `ml/models/metadata.json`.

### 3. Start the FastAPI Backend
```powershell
uvicorn backend.main:app --reload --port 8000
```
API docs are available at `http://127.0.0.1:8000/docs`.

### 4. Start the React + Vite Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000` in development.

## Running Tests
```powershell
python -m pytest
cd frontend && npm run build
```
