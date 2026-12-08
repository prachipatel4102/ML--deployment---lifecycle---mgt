# Sabarmati FinServe NBFC — Loan Risk Scoring App

End-to-end loan default risk scoring application built for a fictional NBFC (**Sabarmati FinServe NBFC**).

## Live Demo (Streamlit Community Cloud)
- **URL:** _Pending manual deployment on Streamlit Community Cloud (free plan) from `https://github.com/prachipatel4102/loan_risk_app` (`app.py`)._

## Test Applications & Results

Verified identically across the FastAPI `/score` endpoint (`API_URL` mode) and direct `scoring.score_application` mode:

| Monthly Income (INR) | Loan Amount (INR) | Tenure (Months) | Credit Score | Existing EMI (INR) | Default Probability | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 120,000 | 200,000 | 36 | 780 | 5,000 | 0.024 | Approve |
| 45,000 | 250,000 | 24 | 580 | 8,000 | 0.496 | Review |
| 22,000 | 400,000 | 12 | 450 | 9,000 | 0.940 | Reject |

## Project Steps (Training to Deployment)

1. **Synthetic Data & Model Training (`loan_risk_training.ipynb`)**
   - Generated 4,000 synthetic loan applications using `np.random.default_rng(42)` across income, loan amount, tenure, credit score, and existing EMI.
   - Trained `RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)` on a stratified 80/20 split (80% test accuracy).
   - Exported the model to `loan_model.joblib`.
2. **Shared Scoring Module & FastAPI Service (`scoring.py`, `api.py`)**
   - `scoring.py` loads `loan_model.joblib` once and returns `default_probability` (3 decimals) and `decision` (`Approve` < `0.30`, `Review` `0.30`–`<0.60`, `Reject` >= `0.60`).
   - `api.py` exposes a Pydantic-validated `POST /score` endpoint via `uvicorn api:app --port 8000`, verified with Postman.
3. **Streamlit Frontend (`app.py`)**
   - Reads `os.environ.get('API_URL')`: calls `POST /score` via `requests.post` when `API_URL` is set, or falls back to `score_application` directly when unset.
   - Displays the decision using `st.success`, `st.warning`, or `st.error` alongside the probability.
4. **GitHub & Streamlit Community Cloud**
   - Pushed `scoring.py`, `app.py`, `api.py`, `loan_model.joblib`, `requirements.txt` (without `fastapi` or `uvicorn`), and `README.md` to `loan_risk_app`.
   - Deploy `app.py` on Streamlit Community Cloud (free tier) using the GitHub repo above.
