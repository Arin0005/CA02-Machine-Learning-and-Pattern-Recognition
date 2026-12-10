"""Streamlit interface for the fitted Ames Housing CA02 regression pipeline."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Required when joblib restores the pipeline's FunctionTransformer.
from house_preprocessing import apply_absence_rules  # noqa: F401


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "ames_house_model.pkl"
FEATURES_FILE = ROOT / "house_features.pkl"
EXAMPLES_FILE = ROOT / "example_houses.csv"
SCHEMA_FILE = ROOT / "feature_schema.json"

st.set_page_config(
    page_title="Ames House Price Predictor",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_inputs():
    features = joblib.load(FEATURES_FILE)
    with SCHEMA_FILE.open("r", encoding="utf-8") as file:
        schema = json.load(file)
    examples = pd.read_csv(
        EXAMPLES_FILE,
        dtype={"MS SubClass": "string"},
        keep_default_na=False,
        na_values=[""],
    )
    return features, schema, examples


def as_number(value, fallback=0.0):
    if pd.isna(value):
        return fallback
    return float(value)


def clean_input(frame, features, schema):
    """Keep the 75 original fields, with numerical dtypes and literal 'NA' codes."""
    missing = [field for field in features if field not in frame.columns]
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(missing))

    clean = frame.reindex(columns=features).copy()
    for col in schema["numeric_features"] + schema["numeric_ordinal_features"]:
        if col in clean:
            converted = pd.to_numeric(clean[col], errors="coerce")
            bad = clean[col].notna() & converted.isna()
            if bad.any():
                raise ValueError(f"'{col}' contains a non-numeric value.")
            clean[col] = converted

    for col in schema["categorical_features"]:
        if col in clean:
            clean[col] = clean[col].astype("string").str.strip().replace("", pd.NA)

    return clean


def categorical_control(column, value, options, key):
    choices = list(options)
    if "(missing)" not in choices:
        choices.append("(missing)")
    current = "(missing)" if pd.isna(value) else str(value)
    if current not in choices:
        # Allow a historical value from a sample even if not in stored options.
        choices.append(current)
    chosen = st.selectbox(column, choices, index=choices.index(current), key=key)
    return np.nan if chosen == "(missing)" else chosen


def numeric_control(column, value, key):
    start = as_number(value)
    whole_number = column in {
        "Overall Qual", "Overall Cond", "Year Built", "Year Remod/Add",
        "Garage Yr Blt", "Full Bath", "Half Bath", "Bedroom AbvGr",
        "Garage Cars", "TotRms AbvGrd", "Fireplaces", "Kitchen AbvGr",
    }
    if whole_number:
        return st.number_input(column, value=int(start), step=1, key=key)
    return st.number_input(column, value=float(start), step=1.0, key=key)


st.title("🏠 Ames Housing — Price Prediction")
st.caption(
    "Machine Learning & Pattern Recognition CA02 | Historical property data "
    "from Ames, Iowa (2006–2010). Academic demonstration, not a current valuation."
)

needed = [MODEL_FILE, FEATURES_FILE, EXAMPLES_FILE, SCHEMA_FILE]
missing_files = [f.name for f in needed if not f.exists()]
if missing_files:
    st.error("Missing required project files: " + ", ".join(missing_files))
    st.info(
        "Run the included COLAB_EXPORT_CELL.py code at the end of the completed "
        "Colab notebook, download the generated files, and upload them alongside app.py."
    )
    st.stop()

try:
    model = load_model()
    features, schema, examples = load_inputs()
    if not isinstance(features, list) or not features:
        raise ValueError("house_features.pkl does not contain a feature-name list.")
    if len(set(features)) != len(features):
        raise ValueError("Repeated feature names in house_features.pkl.")
    if "Example" not in examples:
        raise ValueError("The example_houses.csv file must contain an Example column.")
    # Detect mismatched assets early, rather than producing a misleading estimate.
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != features:
        raise ValueError("The saved model and saved input feature names do not match.")
    example_inputs = clean_input(examples.drop(columns="Example"), features, schema)
except Exception as exc:
    st.error(f"The saved model or inputs could not be loaded: {exc}")
    st.info("Use the export files created from the same completed Colab run.")
    st.stop()

first_tab, second_tab = st.tabs(["Predict one house", "Predict from CSV"])

with first_tab:
    st.write(
        "Start with a real example house from the training data, then change its "
        "characteristics. All remaining inputs keep that example's original values."
    )
    example_label = st.selectbox("Choose a starting house", examples["Example"].tolist())
    example_idx = examples.index[examples["Example"] == example_label][0]
    starting_values = example_inputs.loc[example_idx].to_dict()

    highlighted = [
        "Gr Liv Area", "Overall Qual", "Overall Cond", "Year Built",
        "Total Bsmt SF", "Lot Area", "Garage Cars", "Full Bath",
        "Bedroom AbvGr", "Garage Area", "Neighborhood", "Central Air",
    ]
    categorical = set(schema["categorical_features"])
    values = dict(starting_values)

    with st.form("property_form"):
        st.subheader("Main property details")
        columns = st.columns(3)
        for i, field in enumerate(highlighted):
            if field not in features:
                continue
            with columns[i % 3]:
                key = f"main_{example_idx}_{field}"
                if field in categorical:
                    values[field] = categorical_control(
                        field, starting_values[field],
                        schema["categories"].get(field, []), key,
                    )
                else:
                    values[field] = numeric_control(field, starting_values[field], key)

        with st.expander("Other property features (optional)"):
            st.caption(
                "These are the remaining features used during training. "
                "Normally the example values can be left unchanged."
            )
            other_fields = [f for f in features if f not in highlighted]
            other_columns = st.columns(3)
            for i, field in enumerate(other_fields):
                with other_columns[i % 3]:
                    key = f"other_{example_idx}_{field}"
                    if field in categorical:
                        values[field] = categorical_control(
                            field, starting_values[field],
                            schema["categories"].get(field, []), key,
                        )
                    else:
                        values[field] = numeric_control(field, starting_values[field], key)

        clicked = st.form_submit_button("Predict sale price", type="primary")

    if clicked:
        try:
            one_row = clean_input(pd.DataFrame([values]), features, schema)
            estimated_price = float(model.predict(one_row)[0])
            st.metric("Estimated sale price", f"${estimated_price:,.0f}")
            st.caption("Prediction based on the saved tuned Bagging regression pipeline.")
        except Exception as exc:
            st.error(f"The prediction could not be completed: {exc}")

with second_tab:
    st.write(
        "Upload a CSV with the original 75 Ames input columns. "
        "Extra columns such as SalePrice, Order and PID are ignored."
    )
    st.download_button(
        "Download CSV template",
        data=examples.drop(columns="Example").head(1).to_csv(index=False).encode("utf-8"),
        file_name="ames_input_template.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Upload property CSV", type=["csv"])
    if uploaded is not None:
        try:
            incoming = pd.read_csv(
                uploaded,
                dtype={"MS SubClass": "string"},
                keep_default_na=False,
                na_values=[""],
            )
            if incoming.empty:
                raise ValueError("The CSV contains no property rows.")
            batch_inputs = clean_input(incoming, features, schema)
            batch_predictions = model.predict(batch_inputs)
            output = incoming.copy()
            output["Predicted SalePrice"] = np.round(batch_predictions, 2)
            st.success(f"Predicted {len(output)} properties.")
            st.dataframe(output[["Predicted SalePrice"]].head(20), use_container_width=True)
            st.download_button(
                "Download predictions",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="ames_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"CSV prediction failed: {exc}")

st.divider()
st.caption(
    "Model selection was based on training cross-validation; the reserved test set "
    "was used for evaluation. Predictions may be inaccurate for unusual properties "
    "or for markets outside the historical Ames dataset."
)
