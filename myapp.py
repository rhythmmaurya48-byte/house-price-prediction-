# myapp.py
# Streamlit app for Bengaluru House Price Prediction
# Usage: streamlit run myapp.py

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ---------- Paths & loaders ----------

@st.cache_resource
def load_model():
    """Load the trained model from the pickle file."""
    model_path = Path(__file__).parent / "House_model_prediction.pkl"
    if not model_path.exists():
        st.error(f"Model file not found at: {model_path}")
        st.stop()
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


@st.cache_data
def load_data():
    """Load the cleaned dataset to infer feature ranges and categories."""
    data_path = Path(__file__).parent / "Cleaned_data.csv"
    if not data_path.exists():
        st.error(f"Cleaned_data.csv not found at: {data_path}")
        st.stop()
    df = pd.read_csv(data_path)
    # Drop unnamed index columns if any
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    return df


def split_features_target(df: pd.DataFrame):
    """
    Try to detect the target (price) column.
    If not obvious, assume the last column is the target.
    """
    cols = list(df.columns)
    target_col = None
    for c in cols:
        cl = c.lower()
        if cl in ("price", "selling_price", "sale_price", "target"):
            target_col = c
            break

    if target_col is None:
        target_col = cols[-1]  # fallback

    X = df.drop(columns=[target_col])
    return X, target_col


# ---------- UI helpers ----------

def build_user_input(X: pd.DataFrame):
    """
    Build Streamlit widgets dynamically from feature dataframe X.
    Returns a 1-row DataFrame with the user inputs.
    """
    st.sidebar.header("Input house details")

    user_values = {}

    for col in X.columns:
        series = X[col].dropna()

        # Numeric feature
        if pd.api.types.is_numeric_dtype(series):
            min_val = float(series.min())
            max_val = float(series.max())
            default = float(series.median())
            # Avoid zero step
            step = (max_val - min_val) / 100.0 if max_val > min_val else 1.0

            user_values[col] = st.sidebar.number_input(
                label=col,
                min_value=min_val,
                max_value=max_val,
                value=default,
                step=step,
            )

        # Categorical / object feature
        else:
            options = sorted(series.astype(str).unique().tolist())
            if len(options) == 0:
                user_values[col] = ""
            else:
                default_index = 0
                user_values[col] = st.sidebar.selectbox(
                    label=col,
                    options=options,
                    index=default_index,
                )

    # Create a DataFrame with the same column order
    input_df = pd.DataFrame([user_values], columns=X.columns)
    return input_df


# ---------- Main app ----------

def main():
    st.set_page_config(
        page_title="Bengaluru House Price Prediction",
        layout="wide",
    )

    st.title("🏠 Bengaluru House Price Prediction")
    st.write(
        "This app uses the trained model in this repo "
        "to estimate house prices based on your inputs."
    )

    model = load_model()
    data = load_data()
    X, target_col = split_features_target(data)

    # Show a small preview of the training data
    with st.expander("See sample of training data"):
        st.write(f"Detected target column: **{target_col}**")
        st.dataframe(data.head())

    # Get user inputs
    input_df = build_user_input(X)

    st.subheader("Your Inputs")
    st.dataframe(input_df)

    # Predict
    if st.button("🔮 Predict Price"):
        try:
            # Try DataFrame directly (for pipelines that expect column names)
            pred = model.predict(input_df)[0]
        except Exception:
            # Fallback: pass raw numpy array
            pred = model.predict(input_df.values)[0]

        st.success(f"Estimated Price: **₹ {pred:,.2f}** (same unit as training data)")


if __name__ == "__main__":
    main()
