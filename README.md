# AI-Powered Digital Twin for Industrial Predictive Intelligence

Enterprise predictive intelligence platform combining **user-provided industrial datasets** (`AI4I 2020`, `NASA IMS`, `NASA C-MAPSS`), isolated ML pipelines (`Random Forest` / `XGBoost`, `Isolation Forest`, `LSTM`), simulated real-time telemetry over WebSocket, interactive 3D Digital Twin (Three.js / React Three Fiber), rule-based health scoring, deduplicated alerts, maintenance recommendations, historical analytics, and PDF/CSV reports.

> **Important data integrity rules**
> - Real datasets are **never** downloaded automatically or replaced with synthetic stand-ins.
> - Each dataset maps strictly to its own physical machine system and pipeline:
>   - `backend/datasets/AI4I/` → Machine Failure Prediction (Random Forest & XGBoost)
>   - `backend/datasets/NASA_IMS/` → Bearing Vibration Analysis & Anomaly Detection (Isolation Forest)
>   - `backend/datasets/NASA_CMAPSS/` → Remaining Useful Life Estimation in **cycles** (LSTM)
> - Live monitoring telemetry is clearly labeled as **SIMULATED** and is never misrepresented as physical sensor data or fed into unrelated dataset models.

## Setup

### 1. Place your three downloaded datasets
Keep original filenames intact inside:
- `backend/datasets/AI4I/` — e.g. `ai4i2020.csv`
- `backend/datasets/NASA_IMS/` — extracted folders such as `1st_test/`, `2nd_test/`, `3rd_test/`
- `backend/datasets/NASA_CMAPSS/` — `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (and any `FD002`–`FD004` subsets)

You can also upload files directly from the **Dataset Management** page in the UI.

### 2. MySQL Database
```sql
CREATE USER 'twin'@'localhost' IDENTIFIED BY 'your-password';
CREATE USER 'twin'@'127.0.0.1' IDENTIFIED BY 'your-password';
GRANT ALL ON industrial_twin.* TO 'twin'@'localhost';
GRANT ALL ON industrial_twin.* TO 'twin'@'127.0.0.1';
```

### 3. Backend
```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env: set DB_PASSWORD, SECRET_KEY, and ADMIN_PASSWORD
uvicorn app.main:app --port 8000
```
API docs: http://127.0.0.1:8000/docs

### 4. Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173 and log in with `ADMIN_USERNAME` / `ADMIN_PASSWORD`.

## Verification
```powershell
cd backend
pytest tests/test_pipelines.py -q
```
