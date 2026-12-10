from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# App configuration and project constants
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes KNN | ML Explorer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes_knn_dataset.csv"
MODEL_PATH = BASE_DIR / "knn_model.joblib"

FEATURES = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "insulin",
    "cholesterol",
    "family_history",
    "physical_activity_hrs_week",
]
TARGET = "diabetes"
DISPLAY_NAMES = {
    "age": "Age",
    "bmi": "BMI",
    "glucose": "Glucose",
    "blood_pressure": "Blood pressure",
    "insulin": "Insulin",
    "cholesterol": "Cholesterol",
    "family_history": "Family history",
    "physical_activity_hrs_week": "Physical activity",
}
DESCRIPTIONS = {
    "age": "Age in years",
    "bmi": "Body mass index",
    "glucose": "Measurement unit not specified in project files",
    "blood_pressure": "Measurement unit not specified in project files",
    "insulin": "Measurement unit not specified in project files",
    "cholesterol": "Measurement unit not specified in project files",
    "family_history": "0 = No · 1 = Yes",
    "physical_activity_hrs_week": "Hours per week",
}


# ---------------------------------------------------------------------
# Data and model loading
# ---------------------------------------------------------------------
@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.name}. Place it beside app.py."
        )
    data = pd.read_csv(DATA_PATH)
    required = set(FEATURES + [TARGET])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if data[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError("The project dataset contains missing values.")
    return data


@st.cache_resource
def load_model_and_scaler():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.name}. Place it beside app.py."
        )

    data = load_dataset()
    X = data[FEATURES]
    y = data[TARGET]

    # Recreate the exact split used in KNN.ipynb. The notebook saves the
    # estimator but not its fitted StandardScaler, so this recovers the
    # scaler from the same training rows.
    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    scaler = StandardScaler()
    scaler.fit(X_train)

    # joblib/pickle models should be loaded with the same scikit-learn
    # version used to train them (requirements.txt pins 1.9.0).
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        model = joblib.load(MODEL_PATH)

    return model, scaler


try:
    df = load_dataset()
    model, scaler = load_model_and_scaler()
except Exception as exc:
    st.error(f"Unable to start the application: {exc}")
    st.info(
        "Check that app.py, diabetes_knn_dataset.csv, and knn_model.joblib "
        "are in the same folder, then install requirements.txt."
    )
    st.stop()


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(14,165,163,.10), transparent 28rem),
          radial-gradient(circle at 95% 8%, rgba(99,102,241,.09), transparent 26rem);
    }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -0.035em; }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #063b46 0%, #087e83 55%, #4f72c8 100%);
        box-shadow: 0 18px 45px rgba(5, 70, 82, .18);
        margin-bottom: 1.2rem;
    }
    .hero-kicker { color: #b9f3e9; font-size: .78rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
    .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.15rem); margin: .45rem 0 .5rem; }
    .hero p { color: rgba(255,255,255,.86); font-size: 1.03rem; max-width: 760px; margin: 0; }
    .metric-card {
        background: rgba(255,255,255,.82);
        border: 1px solid rgba(100,116,139,.16);
        border-radius: 18px;
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 24px rgba(15,23,42,.045);
        min-height: 105px;
    }
    .metric-label { color: #64748b; font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; }
    .metric-value { color: #0f3340; font-family: 'Manrope', sans-serif; font-size: 1.8rem; font-weight: 800; margin-top: .2rem; }
    .soft-panel {
        background: rgba(255,255,255,.78);
        border: 1px solid rgba(100,116,139,.16);
        border-radius: 20px;
        padding: 1.25rem 1.4rem;
    }
    .result-positive {
        border-left: 6px solid #d97706; background: #fff8eb;
        border-radius: 14px; padding: 1.1rem 1.3rem;
    }
    .result-negative {
        border-left: 6px solid #0d9488; background: #edfbf8;
        border-radius: 14px; padding: 1.1rem 1.3rem;
    }
    div.stButton > button[kind="primary"] {
        border: 0; border-radius: 12px; font-weight: 700;
        background: linear-gradient(100deg, #087e83, #426bc2);
        padding: .65rem 1.2rem;
    }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(100,116,139,.14); }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 Diabetes KNN")
    st.caption("Machine-learning exploration")
    page = st.radio(
        "NAVIGATION",
        ["🏠 Overview", "🔎 Predict", "📊 Dataset explorer", "ℹ️ About the model"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Model configuration**")
    st.markdown("- Algorithm: K-Nearest Neighbors")
    st.markdown("- Neighbors: 13")
    st.markdown("- Preprocessing: StandardScaler")
    st.caption("Educational demo · Not for clinical use")


# ---------------------------------------------------------------------
# Reusable summary metrics
# ---------------------------------------------------------------------
def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if page == "🏠 Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Machine learning · Classification</div>
          <h1>Understand the patterns.<br>Explore the prediction.</h1>
          <p>A clean, interactive interface for exploring the supplied diabetes dataset
          and a K-Nearest Neighbors model trained in the project notebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total = len(df)
    positive = int((df[TARGET] == 1).sum())
    negative = int((df[TARGET] == 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Dataset records", f"{total:,}")
    with c2:
        metric_card("Input features", str(len(FEATURES)))
    with c3:
        metric_card("Positive labels", f"{positive:,}")
    with c4:
        metric_card("KNN neighbors", "13")

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### The project at a glance")
        st.markdown(
            """
            <div class="soft-panel">
              <h4>From features to a class estimate</h4>
              <p>Enter eight feature values on the Predict page. The app applies the
              reconstructed training scaler and sends the scaled values to the saved KNN model.</p>
              <p><b>Class 0</b> = negative label &nbsp; · &nbsp; <b>Class 1</b> = positive label</p>
              <p style="color:#64748b;font-size:.9rem;margin-bottom:0">The dataset files do not specify units for several laboratory-style measurements.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Target distribution")
        counts = df[TARGET].value_counts().sort_index().rename(
            index={0: "Class 0 · Negative", 1: "Class 1 · Positive"}
        )
        st.bar_chart(counts, color="#0d9488")
        st.caption("Distribution in the supplied dataset; not population prevalence.")

    st.write("")
    st.markdown("### Feature snapshot")
    st.dataframe(df[FEATURES].describe().T, use_container_width=True)
    st.warning(
        "This application is an educational demonstration, not a diagnosis or a "
        "clinically validated risk assessment. Please do not use predictions to "
        "make medical decisions."
    )


# ---------------------------------------------------------------------
# Prediction page
# ---------------------------------------------------------------------
elif page == "🔎 Predict":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Interactive model</div>
          <h1>Explore a prediction</h1>
          <p>Provide values for the eight model inputs. Dataset ranges are shown as
          guidance only; they are not medical reference ranges.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Use values in the same units and measurement conventions as the training "
        "data. The supplied project files do not document all measurement units."
    )

    ranges = df[FEATURES].agg(["min", "max"])
    defaults = df[FEATURES].median(numeric_only=True)

    with st.form("prediction_form"):
        st.markdown("### Personal and lifestyle features")
        a, b = st.columns(2)
        with a:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120,
                value=int(defaults["age"]), step=1,
                help=f"Dataset span: {ranges.loc['min','age']:.0f}–{ranges.loc['max','age']:.0f}",
            )
            bmi = st.number_input(
                "BMI", min_value=0.0, max_value=100.0,
                value=float(defaults["bmi"]), step=0.1, format="%.1f",
                help=f"Dataset span: {ranges.loc['min','bmi']:.1f}–{ranges.loc['max','bmi']:.1f}",
            )
            family_label = st.selectbox("Family history", ["No", "Yes"])
            activity = st.number_input(
                "Physical activity (hours/week)", min_value=0.0, max_value=100.0,
                value=float(defaults["physical_activity_hrs_week"]), step=0.1,
                help="Dataset values are recorded in hours per week.",
            )
        with b:
            glucose = st.number_input(
                "Glucose", min_value=0, max_value=1000,
                value=int(defaults["glucose"]), step=1,
                help=f"Dataset span: {ranges.loc['min','glucose']:.0f}–{ranges.loc['max','glucose']:.0f}. Unit not documented.",
            )
            blood_pressure = st.number_input(
                "Blood pressure", min_value=0, max_value=300,
                value=int(defaults["blood_pressure"]), step=1,
                help=f"Dataset span: {ranges.loc['min','blood_pressure']:.0f}–{ranges.loc['max','blood_pressure']:.0f}. Unit not documented.",
            )
            insulin = st.number_input(
                "Insulin", min_value=0, max_value=2000,
                value=int(defaults["insulin"]), step=1,
                help=f"Dataset span: {ranges.loc['min','insulin']:.0f}–{ranges.loc['max','insulin']:.0f}. Unit not documented.",
            )
            cholesterol = st.number_input(
                "Cholesterol", min_value=0, max_value=1000,
                value=int(defaults["cholesterol"]), step=1,
                help=f"Dataset span: {ranges.loc['min','cholesterol']:.0f}–{ranges.loc['max','cholesterol']:.0f}. Unit not documented.",
            )

        submitted = st.form_submit_button(
            "✨ Run prediction", type="primary", use_container_width=True
        )

    if submitted:
        input_values = {
            "age": age,
            "bmi": bmi,
            "glucose": glucose,
            "blood_pressure": blood_pressure,
            "insulin": insulin,
            "cholesterol": cholesterol,
            "family_history": 1 if family_label == "Yes" else 0,
            "physical_activity_hrs_week": activity,
        }
        input_df = pd.DataFrame([input_values], columns=FEATURES)
        scaled_input = scaler.transform(input_df)
        prediction = int(model.predict(scaled_input)[0])

        st.divider()
        st.markdown("### Model output")
        if prediction == 1:
            st.markdown(
                """
                <div class="result-positive">
                  <div style="font-size:.78rem;font-weight:700;letter-spacing:.08em;color:#92400e">PREDICTED CLASS</div>
                  <div style="font-size:1.8rem;font-weight:800;color:#78350f">Class 1 · Positive label</div>
                  <div style="color:#92400e">The model assigned this input to the positive class.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="result-negative">
                  <div style="font-size:.78rem;font-weight:700;letter-spacing:.08em;color:#0f766e">PREDICTED CLASS</div>
                  <div style="font-size:1.8rem;font-weight:800;color:#134e4a">Class 0 · Negative label</div>
                  <div style="color:#0f766e">The model assigned this input to the negative class.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_input)[0]
            probability_map = dict(zip(model.classes_, probabilities))
            p0 = float(probability_map.get(0, 0))
            p1 = float(probability_map.get(1, 0))
            st.write("")
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                metric_card("Model score · Class 0", f"{p0:.1%}")
            with pcol2:
                metric_card("Model score · Class 1", f"{p1:.1%}")
            st.caption(
                "These are the classifier's internal probability estimates, not "
                "clinically calibrated probabilities or a diagnosis."
            )

        with st.expander("Review submitted feature values"):
            st.dataframe(input_df.T.rename(columns={0: "Entered value"}), use_container_width=True)

        st.warning(
            "This result is not a diagnosis and must not be used to rule diabetes "
            "in or out. If you have concerns, discuss appropriate testing and "
            "interpretation with a qualified healthcare professional."
        )


# ---------------------------------------------------------------------
# Dataset explorer
# ---------------------------------------------------------------------
elif page == "📊 Dataset explorer":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Know your data</div>
          <h1>Dataset explorer</h1>
          <p>Inspect the supplied records, feature distributions, and target balance.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Rows", f"{df.shape[0]:,}")
    with c2:
        metric_card("Columns", str(df.shape[1]))
    with c3:
        metric_card("Missing values", str(int(df.isna().sum().sum())))

    tab1, tab2, tab3 = st.tabs(["Data preview", "Feature statistics", "Target balance"])
    with tab1:
        st.dataframe(df, use_container_width=True, height=420)
        st.download_button(
            "⬇️ Download dataset CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="diabetes_knn_dataset.csv",
            mime="text/csv",
        )
    with tab2:
        st.dataframe(df[FEATURES].describe().T, use_container_width=True)
        selected_feature = st.selectbox(
            "Choose a feature to inspect", FEATURES,
            format_func=lambda x: DISPLAY_NAMES[x],
        )
        st.bar_chart(df[selected_feature].value_counts().sort_index(), color="#5478c8")
        st.caption(DESCRIPTIONS[selected_feature])
    with tab3:
        target_counts = (
            df[TARGET].value_counts().sort_index()
            .rename(index={0: "Class 0 · Negative", 1: "Class 1 · Positive"})
        )
        st.bar_chart(target_counts, color="#0d9488")
        st.dataframe(
            pd.DataFrame({
                "Class": ["0 · Negative", "1 · Positive"],
                "Records": [
                    int((df[TARGET] == 0).sum()),
                    int((df[TARGET] == 1).sum()),
                ],
                "Share": [
                    f"{(df[TARGET] == 0).mean():.1%}",
                    f"{(df[TARGET] == 1).mean():.1%}",
                ],
            }),
            hide_index=True,
            use_container_width=True,
        )


# ---------------------------------------------------------------------
# Model information
# ---------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Behind the prediction</div>
          <h1>About the KNN model</h1>
          <p>A transparent overview of the training approach recorded in the supplied notebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### How K-Nearest Neighbors works")
    st.write(
        "KNN compares a new observation with examples in the training data. "
        "It identifies the nearest neighbors in the scaled feature space and "
        "predicts the class supported by those neighbors."
    )

    st.markdown("### Training setup")
    config = pd.DataFrame(
        {
            "Setting": [
                "Estimator", "Number of neighbors", "Train/test split",
                "Stratification", "Random state", "Feature scaling",
                "Input features", "Target",
            ],
            "Value": [
                "KNeighborsClassifier", "13", "80% / 20%", "Enabled",
                "42", "StandardScaler", "8", "diabetes",
            ],
        }
    )
    st.dataframe(config, hide_index=True, use_container_width=True)

    st.markdown("### Preprocessing detail")
    st.write(
        "The notebook fits StandardScaler using the training partition and transforms "
        "both training and test features. It saves the KNN estimator, but not the "
        "scaler. This app recreates the same stratified split with random_state=42 "
        "and fits a scaler on that training partition before inference."
    )
    st.markdown("### Recommended next improvement")
    st.write(
        "For future training, place StandardScaler and KNeighborsClassifier inside "
        "a single scikit-learn Pipeline and save the whole pipeline. This makes "
        "preprocessing and prediction travel together as one artifact."
    )

    st.warning(
        "The dataset and notebook do not provide clinical validation, measurement "
        "units for several inputs, or evidence that this model is suitable for "
        "real-world screening. Treat all outputs as educational only."
    )

st.divider()
st.caption(
    "Diabetes KNN Explorer · Built with Streamlit and scikit-learn · "
    "For education only, not medical advice."
)
