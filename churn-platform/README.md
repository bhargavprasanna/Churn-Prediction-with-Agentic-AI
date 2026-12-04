# Churn Prediction System
Per-company accounts, separate **Train** (labelled history) and **Predict** (unlabelled customers) flows, 8 competing models + calibration,
plan-aware offers, multi-customer review with a sidebar of actions, and a plain-language audit log. See Setup_and_Run_Guide.pdf.
```
pip install -r backend/requirements.txt && python sample_data/make_sample.py
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000        # open http://localhost:8000 and Register your company
python -m pytest tests -q                                            # from project root (about 2 minutes)
```
Data, models and logs live in DATA_DIR (default: ./data). APK: push to GitHub, run the "Build APK" workflow with your backend URL.
