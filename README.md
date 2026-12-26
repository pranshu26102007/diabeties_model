# Diabetes Prediction App

A learning/demo project with a Streamlit frontend, FastAPI backend, and your
uploaded `mymodel2.pkl` Logistic Regression model.

## Project structure

```text
diabetes_prediction_app/
├── backend/
│   ├── __init__.py
│   └── main.py
├── frontend/
│   └── app.py
├── models/
│   └── mymodel2.pkl
├── requirements.txt
└── README.md
```

## Important: verify model preprocessing first

The supplied pickle is a `LogisticRegression` model with `n_features_in_ = 45`.
Your UI collects these 8 columns:

`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
DiabetesPedigreeFunction, Age`

The backend currently uses `PolynomialFeatures(degree=2, include_bias=True)` to
expand 8 inputs to 45 features. This is a plausible dimensional match, **not
proof** that this was the preprocessing used during training. If the training
workflow also used a scaler, imputation, feature selection, or another
transformation, predictions from this demo will not reproduce the trained
workflow correctly.

For reliable results, save and load the complete fitted preprocessing +
classifier pipeline (for example, a scikit-learn `Pipeline`) and use that
pipeline directly in `backend/main.py`. Do not fit a new scaler on a single
patient input.

The pickle was serialized with scikit-learn 1.6.1. The requirements pin that
version to reduce serialization compatibility problems. Only load pickle/joblib
files that you trust.

## 1. Create and activate a virtual environment

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Start FastAPI backend

Run from the project root (the folder containing `backend` and `frontend`):

```bash
uvicorn backend.main:app --reload
```

Backend:

- API root: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

Keep this terminal running.

## 4. Start Streamlit frontend

Open a second terminal, activate the same virtual environment, then run from
the project root:

```bash
streamlit run frontend/app.py
```

Streamlit normally opens at http://localhost:8501.

If your API is hosted elsewhere, set `API_URL` before launching Streamlit.

PowerShell:

```powershell
$env:API_URL="http://127.0.0.1:8000"
streamlit run frontend/app.py
```

macOS / Linux:

```bash
export API_URL="http://127.0.0.1:8000"
streamlit run frontend/app.py
```

## API example

`POST /predict`

```json
{
  "Pregnancies": 1,
  "Glucose": 120,
  "BloodPressure": 70,
  "SkinThickness": 20,
  "Insulin": 79,
  "BMI": 25,
  "DiabetesPedigreeFunction": 0.5,
  "Age": 30
}
```

## Notes

- Input bounds are basic UI/API validation, not clinical reference ranges.
- A model probability is not an individual's medically calibrated risk.
- This project is not a medical device and must not be used to diagnose or
  make treatment decisions.
- For deployment, restrict CORS, add authentication/rate limits as appropriate,
  and use HTTPS.
