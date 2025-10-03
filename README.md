# Customer Churn Prediction Streamlit App

This repository contains a Streamlit app (`app.py`) that lets you interactively predict customer churn using pre-trained models and a scaler.

Files:
- `app.py` - Streamlit application. Use the sidebar to enter customer features and choose a model.
- `scaler.joblib` - StandardScaler used to scale numeric features.
- `tuned_random_forest_model.joblib` - Tuned Random Forest classifier (best performing model).
- Other `.joblib` model files (if present) will also be available in the model selection dropdown.
- `requirements.txt` - minimal dependencies for running the app.

Run the app:

```powershell
# (1) create a virtual environment if desired
python -m venv .venv; .\.venv\Scripts\Activate.ps1
# (2) install dependencies
pip install -r requirements.txt
# (3) start the Streamlit app
streamlit run e:/ADS/FA2/app.py
```

Notes:
- The app performs manual preprocessing (binary mapping, one-hot encoding using a stable ordering, then scaling numeric features). If you used a different pipeline for training, replace the preprocessing in `app.py` or save and reuse the training pipeline to ensure identical behavior.
