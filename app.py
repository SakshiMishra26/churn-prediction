import os
from typing import Dict, Any, List

import joblib
import os
from typing import Dict, Any, List

import joblib
import numpy as np
import pandas as pd
import streamlit as st


def load_models(model_files: Dict[str, str]) -> Dict[str, Any]:
    """Load models from given file paths if they exist."""
    loaded = {}
    for display_name, path in model_files.items():
        if os.path.exists(path):
            try:
                loaded[display_name] = joblib.load(path)
            except Exception as e:
                st.warning(f"Failed to load {path}: {e}")
        else:
            # file not found, skip
            continue
    return loaded


st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("Customer Churn Prediction")

# prettier sidebar header
st.sidebar.markdown("# 🧾 Customer Input Features")
st.sidebar.markdown("Use the sections below to enter values for a single customer. Select a model and click **Predict Churn**.")

# Attempt to locate the scaler and model files in the workspace.
# We include several common filename variants to be robust to naming differences.
base_dir = os.path.dirname(__file__)

scaler_path_candidates = [
    os.path.join(base_dir, "scaler.joblib"),
    os.path.join(base_dir, "scaler.pkl"),
]

model_path_candidates = {
    "Tuned Random Forest": os.path.join(base_dir, "tuned_random_forest_model.joblib"),
    "Random Forest (baseline)": os.path.join(base_dir, "random_forest_baseline_model.joblib"),
    "Random Forest": os.path.join(base_dir, "random_forest_model.joblib"),
    "Logistic Regression": os.path.join(base_dir, "logistic_regression_model.joblib"),
    "Decision Tree": os.path.join(base_dir, "decision_tree_model.joblib"),
    "SVM": os.path.join(base_dir, "svm_model.joblib"),
    "Support Vector Machine": os.path.join(base_dir, "support_vector_machine_model.joblib"),
}

# Find scaler
scaler = None
for p in scaler_path_candidates:
    if os.path.exists(p):
        try:
            scaler = joblib.load(p)
            break
        except Exception as e:
            st.warning(f"Could not load scaler at {p}: {e}")

if scaler is None:
    st.warning("No scaler found (expected 'scaler.joblib'). Scaling step will be skipped and predictions may be wrong.")

# Load available models
models = load_models(model_path_candidates)

if len(models) == 0:
    st.error("No model files were found in the workspace. Place your .joblib models next to this app and restart Streamlit.")

# Sidebar: model selector at top (easy to change)
model_choice = st.sidebar.selectbox("Choose model for prediction", list(models.keys()) if models else [])
if model_choice:
    st.sidebar.caption(f"Selected model: {model_choice}")

# Group inputs into logical sections for a cleaner UI
with st.sidebar.expander("Demographics", expanded=True):
    gender = st.selectbox("Gender", ["Male", "Female"], index=1)
    SeniorCitizen = st.selectbox("Senior Citizen", ["No", "Yes"])  # map to 0/1
    Partner = st.selectbox("Partner", ["No", "Yes"])  # map to 0/1
    Dependents = st.selectbox("Dependents", ["No", "Yes"])  # map to 0/1

with st.sidebar.expander("Services", expanded=True):
    PhoneService = st.selectbox("Phone Service", ["No", "Yes"])  # map to 0/1
    MultipleLines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    OnlineSecurity = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
    OnlineBackup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
    DeviceProtection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
    TechSupport = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
    StreamingTV = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
    StreamingMovies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])

with st.sidebar.expander("Contract & Payment", expanded=False):
    Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    PaperlessBilling = st.selectbox("Paperless Billing", ["No", "Yes"])  # map to 0/1
    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

with st.sidebar.expander("Charges & Tenure", expanded=False):
    tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, max_value=150.0, value=70.0)
    TotalCharges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=1500.0)

# small footer in sidebar
st.sidebar.markdown("---")
st.sidebar.caption("Tip: expand each section to see/modify inputs. Defaults chosen for a typical customer.")

# Main area helper card
st.info("Enter customer details on the left, pick a model, then press **Predict Churn**. The app will show processed features and the prediction below.")


def build_input_dataframe() -> pd.DataFrame:
    """Create a single-row dataframe from sidebar inputs.

    This function performs the manual binary mappings (Yes/No -> 1/0, Male/Female -> 1/0),
    then applies one-hot encoding for multi-class categorical variables and ensures the
    final DataFrame has the full set of expected columns (adds missing dummy columns with 0).
    """
    # Raw mapping for binary features
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}

    # Start with original values in a dict
    raw = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
    }

    df = pd.DataFrame([raw])

    # Binary feature encoding (manual)
    df["gender"] = df["gender"].map(binary_map)
    df["SeniorCitizen"] = df["SeniorCitizen"].map(binary_map)
    df["Partner"] = df["Partner"].map(binary_map)
    df["Dependents"] = df["Dependents"].map(binary_map)
    df["PhoneService"] = df["PhoneService"].map(binary_map)
    df["PaperlessBilling"] = df["PaperlessBilling"].map(binary_map)

    # Define the multi-class categorical columns and the exact categories used in training
    multiclass_categories = {
        "MultipleLines": ["No phone service", "No", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No internet service", "No", "Yes"],
        "OnlineBackup": ["No internet service", "No", "Yes"],
        "DeviceProtection": ["No internet service", "No", "Yes"],
        "TechSupport": ["No internet service", "No", "Yes"],
        "StreamingTV": ["No internet service", "No", "Yes"],
        "StreamingMovies": ["No internet service", "No", "Yes"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    }

    categorical_cols = list(multiclass_categories.keys())

    # One-hot encode the categorical columns
    dummies = pd.get_dummies(df[categorical_cols])

    # Build the full list of dummy column names we expect (exact names as produced by pd.get_dummies)
    expected_dummy_cols: List[str] = []
    for col, cats in multiclass_categories.items():
        for cat in cats:
            expected_dummy_cols.append(f"{col}_{cat}")

    # Ensure all expected dummy columns exist (add any missing with 0)
    for c in expected_dummy_cols:
        if c not in dummies.columns:
            dummies[c] = 0

    # Keep only expected dummies and ensure column order is stable
    dummies = dummies[expected_dummy_cols]

    # Numeric columns (we will scale these later)
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    # Binary columns already encoded
    binary_cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]

    # Concatenate everything
    final_df = pd.concat([df[binary_cols + numeric_cols].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)

    # At this point final_df contains raw numeric values for tenure/MonthlyCharges/TotalCharges
    return final_df


def scale_numeric(df_input: pd.DataFrame, scaler_obj) -> pd.DataFrame:
    """Scale numeric columns using the provided scaler object.

    Expects scaler to transform columns in the order: ['tenure', 'MonthlyCharges', 'TotalCharges']
    """
    df = df_input.copy()
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    if scaler_obj is None:
        st.warning("No scaler provided; returning unscaled numeric features.")
        return df

    try:
        scaled = scaler_obj.transform(df[numeric_cols])
    except Exception as e:
        st.warning(f"Scaler transform failed: {e}. Returning unscaled values.")
        return df

    # Replace numeric cols with scaled values
    df[numeric_cols] = scaled
    return df


def align_with_model(df_input: pd.DataFrame, model) -> pd.DataFrame:
    """Attempt to reorder / select columns to match the model's expected input.

    Strategy:
    - If the model exposes feature_names_in_, use that ordering.
    - Otherwise, if the number of features matches and the set of column names matches, reorder.
    - Otherwise, fall back to the current df_input order but warn the user.
    """
    df = df_input.copy()

    # If model has feature names, use them
    model_feature_names = None
    if hasattr(model, "feature_names_in_"):
        model_feature_names = list(getattr(model, "feature_names_in_"))

    if model_feature_names is not None:
        missing = [c for c in model_feature_names if c not in df.columns]
        if missing:
            st.warning(f"Model expects columns that are missing from the input: {missing}. Predictions may fail.")
        # Add any missing columns with zeros
        for c in model_feature_names:
            if c not in df.columns:
                df[c] = 0
        # Reorder
        return df[model_feature_names]

    # No explicit feature names from model. Try to match by set equality
    try:
        # Some models keep a list of feature names in .columns_ or others; try common attributes
        possible = None
        for attr in ("columns_", "feature_names_"):
            if hasattr(model, attr):
                possible = list(getattr(model, attr))
                break

        if possible is not None and set(possible) == set(df.columns):
            return df[possible]
    except Exception:
        pass

    # Last-resort: if counts match, return df as-is
    if hasattr(model, "n_features_in_"):
        if model.n_features_in_ != df.shape[1]:
            st.warning(
                f"Model expects {model.n_features_in_} features but input contains {df.shape[1]}. Prediction may raise an error."
            )

    return df


predict_button = st.button("Predict Churn")

if predict_button:
    if not models:
        st.error("No models available to make predictions.")
    else:
        # Build, preprocess and align input
        input_df = build_input_dataframe()
        input_scaled = scale_numeric(input_df, scaler)

        # Choose model
        model = models.get(model_choice)
        if model is None:
            st.error("Selected model is not available. Choose another model.")
        else:
            # Attempt to align columns to what the model expects
            prepared = align_with_model(input_scaled, model)

            st.subheader("Processed input features")
            st.write(prepared)

            # Predict
            try:
                pred = model.predict(prepared)
            except Exception as e:
                st.error(f"Model prediction failed: {e}")
                pred = None

            if pred is not None:
                # Interpret model output safely. Models may return numeric labels (0/1) or strings like 'Yes'/'No'.
                raw_label = pred[0]
                predicted_class = None

                # Try numeric first
                try:
                    predicted_class = int(raw_label)
                except Exception:
                    # Fallback mapping for common string labels
                    s = str(raw_label).strip().lower()
                    if s in ("no", "no churn", "stay", "not churn", "0"):
                        predicted_class = 0
                    elif s in ("yes", "churn", "1"):
                        predicted_class = 1
                    else:
                        # Unknown label - show raw output and abort
                        st.warning(f"Unrecognized model output label: {raw_label}. Showing raw prediction.")
                        st.write({"raw_prediction": raw_label})

                # Try to get probability
                proba = None
                if hasattr(model, "predict_proba"):
                    try:
                        proba = model.predict_proba(prepared)[0]
                    except Exception:
                        proba = None

                if predicted_class is not None:
                    # Determine a friendly label for the predicted class.
                    # Prefer model.classes_ if available, but if those are numeric (0/1) map them to 'Stay'/'Churn'.
                    label_name = None
                    classes = None
                    if hasattr(model, "classes_"):
                        try:
                            classes = list(getattr(model, "classes_"))
                            raw_label = classes[int(predicted_class)]
                            # If the model's class label is numeric (0/1), map to human-friendly strings
                            try:
                                if isinstance(raw_label, (int, np.integer)) or str(raw_label).strip() in ("0", "1"):
                                    label_name = "Stay" if int(raw_label) == 0 else "Churn"
                                else:
                                    label_name = str(raw_label)
                            except Exception:
                                label_name = str(raw_label)
                        except Exception:
                            label_name = None

                    if label_name is None:
                        label_name = ("Stay" if int(predicted_class) == 0 else "Churn")

                    # Get probability for the predicted class if available
                    prob_pct = None
                    try:
                        if proba is not None and len(proba) > int(predicted_class):
                            prob_pct = float(proba[int(predicted_class)]) * 100.0
                    except Exception:
                        prob_pct = None

                    # Friendly sentence
                    if prob_pct is not None:
                        friendly = f"Likely to {label_name} — {prob_pct:.1f}%"
                    else:
                        friendly = f"Likely to {label_name}."

                    # Use success for Stay-like predictions, error for Churn-like predictions
                    if int(predicted_class) == 0:
                        st.success(friendly, icon="✅")
                    else:
                        st.error(friendly, icon="⚠️")

                    # Compact caption showing full probability vector in a readable form
                    if proba is not None:
                        # If model exposes class labels, show mapping; otherwise show numeric order
                        try:
                            display_classes = classes if classes is not None else (list(getattr(model, "classes_")) if hasattr(model, "classes_") else list(range(len(proba))))
                            prob_items = [f"{display_classes[i]}: {proba[i]:.3f}" for i in range(len(proba))]
                            st.caption("Class probabilities — " + ", ".join(prob_items))
                        except Exception:
                            st.caption("Probabilities — " + ", ".join([f"{p:.3f}" for p in proba]))

            # End prediction block
