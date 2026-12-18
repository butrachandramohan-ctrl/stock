# Tata Steel Market Intelligence Platform — Step 1

AI-Powered Stock Price Prediction and Market Intelligence System (Step 1: Project Setup, CSV Ingestion, Data Validation, Preprocessing, and Financial Analytics Dashboard).

## Project Structure

```text
tata-steel-intelligence/
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   ├── routes/
│   │   ├── upload_routes.py
│   │   └── dataset_routes.py
│   ├── services/
│   │   ├── csv_service.py
│   │   ├── validation_service.py
│   │   └── preprocessing_service.py
│   ├── utils/
│   │   └── file_utils.py
│   ├── tests/
│   │   └── test_api.py
│   ├── uploads/
│   └── processed/
├── frontend/
│   ├── index.html
│   ├── upload.html
│   ├── dataset.html
│   ├── css/style.css
│   └── js/
│       ├── app.js
│       ├── upload.js
│       └── dashboard.js
├── .env.example
├── .gitignore
└── README.md
```

## Features Implemented (Step 1)

- **CSV Upload & Column Detection**: Drag-and-drop or browse `.csv` files with progress indicator, extension/content validation, safe server-side filenames, and automatic OHLCV column detection (with interactive mapping when columns are missing or ambiguous).
- **10-Point Dataset Validation**: Empty dataset check, column check, date parsing & invalid date detection, missing-value detection, exact & date duplicate detection, numerical type validation, positive stock-price & non-negative volume checks, and OHLC consistency checks.
- **Leakage-Safe Preprocessing**: Standardizes dates to `YYYY-MM-DD`, sorts chronologically, removes exact duplicates after reporting, and handles missing numerical values via **Forward Fill** (past values only), **Drop Incomplete Rows**, or **Median Imputation**. Original uploads and cleaned datasets are stored separately, and global normalization is deferred to Step 2.
- **Financial Analytics Dashboard**: Displays dataset overview, price & volume statistics, data quality report, recent upload metadata, and interactive Chart.js visualizations (Closing Price, OHLC comparison, Trading Volume, Quality breakdown).

## Running Locally

1. **Create and activate a virtual environment** (from `tata-steel-intelligence/`):
   ```powershell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\Activate.ps1
   ```

2. **Install backend dependencies**:
   ```powershell
   pip install -r backend\requirements.txt
   ```

3. **Configure environment** (optional):
   ```powershell
   copy .env.example .env
   ```

4. **Start the Flask server**:
   ```powershell
   python backend\app.py
   ```

5. **Open the dashboard**:
   Navigate to `http://127.0.0.1:5000` in your browser.

## Running Tests

```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

## API Endpoints

### Step 1 (Dataset)
- `GET /api/health`
- `POST /api/upload`
- `GET /api/dataset/summary`
- `GET /api/dataset/preview`
- `POST /api/dataset/validate`
- `POST /api/dataset/preprocess`
- `GET /api/dataset/chart-data`

### Step 2 (LSTM Prediction)
- `GET /api/model/config`
- `POST /api/model/train`
- `GET /api/model/status`
- `GET /api/model/training-history`
- `GET /api/model/evaluation`
- `POST /api/prediction/test`
- `POST /api/prediction/forecast`
- `GET /api/prediction/history`
