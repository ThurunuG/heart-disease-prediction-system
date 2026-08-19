"""
Heart Disease Prediction App
-----------------------------
A Streamlit app that trains a Logistic Regression classifier on the
heart disease dataset and lets the user predict risk from comma-separated
feature values.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "heart_disease_data.csv"
IMAGE_PATH = "heart_img.jpg"


# ----------------------------------------------------------------------
# Data & model (cached so they only run once per session, not on every
# keystroke / rerun)
# ----------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def train_model(df: pd.DataFrame):
    """Scale features, split data, and train a Logistic Regression model.

    Returns the fitted model, fitted scaler, feature names, and accuracies.
    """
    X = df.drop(columns="target", axis=1)
    y = df["target"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=2
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    return model, scaler, list(X.columns), train_acc, test_acc


@st.cache_resource
def load_header_image(path: str, width: int = 150):
    img_path = Path(path)
    if not img_path.exists():
        return None
    return Image.open(img_path)


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
def render_prediction(model, scaler, feature_names: list[str]) -> None:
    st.subheader("Predict")
    st.caption(f"Enter {len(feature_names)} comma-separated values in this order: "
               f"{', '.join(feature_names)}")

    input_text = st.text_input("Feature values")

    if not input_text.strip():
        return

    raw_values = [v.strip() for v in input_text.split(",")]

    if len(raw_values) != len(feature_names):
        st.error(f"Expected {len(feature_names)} values, got {len(raw_values)}. "
                  "Please check your input.")
        return

    try:
        values = np.asarray(raw_values, dtype=float).reshape(1, -1)
    except ValueError:
        st.error("All values must be numeric. Please provide comma-separated numbers.")
        return

    scaled_values = scaler.transform(values)  # must match training-time scaling
    prediction = model.predict(scaled_values)[0]
    probability = model.predict_proba(scaled_values)[0][1]  # P(heart disease)

    col1, col2 = st.columns([2, 1])
    with col1:
        if prediction == 0:
            st.success("This person does **not** have heart disease.")
        else:
            st.warning("This person **has** heart disease.")
    with col2:
        st.metric("Estimated risk", f"{probability:.0%}")


def app() -> None:
    st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")

    header_img = load_header_image(IMAGE_PATH)
    if header_img is not None:
        st.image(header_img, width=150)

    st.title("Heart Disease Prediction Model")
    st.caption("Predicts heart disease risk using a Logistic Regression model.")

    if not Path(DATA_PATH).exists():
        st.error(f"Could not find `{DATA_PATH}`. Place the dataset next to this "
                 "script and rerun the app.")
        return

    heart_data = load_data(DATA_PATH)
    model, scaler, feature_names, train_acc, test_acc = train_model(heart_data)

    render_prediction(model, scaler, feature_names)

    tab1, tab2 = st.tabs(["About Data", "Model Performance"])
    with tab1:
        st.write(heart_data)
    with tab2:
        c1, c2 = st.columns(2)
        c1.metric("Train accuracy", f"{train_acc:.2%}")
        c2.metric("Test accuracy", f"{test_acc:.2%}")


if __name__ == "__main__":
    app()