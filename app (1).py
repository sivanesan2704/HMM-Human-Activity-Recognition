import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="HMM Activity Recognition",
    layout="wide"
)

st.title("Human Activity Recognition Using HMM")

st.write(
    "Recognize human activities using simulated "
    "smartphone sensor data."
)

from pathlib import Path
model_path = Path(__file__).resolve().parent / "models" / "hmm_package.pkl"

st.write("Model path:", model_path)
st.write("File exists:", model_path.exists())
st.write("Available files:", [f.name for f in Path(__file__).resolve().parent.iterdir()])
if not model_path.exists():
    st.error("hmm_package.pkl file not found!")
    st.stop()

package = joblib.load(model_path)

models = package["models"]
scaler = package["scaler"]
activity_names = package["activity_names"]
features = package["features"]

uploaded_file = st.file_uploader(
    "Upload sensor CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    if all(col in df.columns for col in features):

        if st.button("Predict Activity"):

            X = df[features].to_numpy()

            X_scaled = scaler.transform(X)

            if len(X_scaled) >= 50:

                sequence = X_scaled[:50]

                scores = {
                    activity: model.score(sequence) / len(sequence)
                    for activity, model in models.items()
                }

                predicted = max(scores, key=scores.get)

                st.success(
                    "Predicted Activity: "
                    + activity_names[predicted]
                )

                st.write("Average log-likelihood scores:")
                st.json(scores)

            else:
                st.warning(
                    "Please upload at least 50 observations."
                )

    else:
        st.error("Required sensor columns are missing.")
