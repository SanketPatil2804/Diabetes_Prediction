# 🩺 Diabetes Prediction with K-Nearest Neighbors (KNN)

An interactive **Streamlit machine-learning demo** that uses a K-Nearest Neighbors (KNN) classifier to estimate whether a record is classified as diabetes-positive or diabetes-negative based on eight input features.

> **Important:** This project is for learning and demonstration only. It is not a medical device, diagnostic tool, or substitute for advice from a qualified healthcare professional. Do not use its output to make health decisions.

---

## ✨ What’s inside

- **KNN classifier** trained with `n_neighbors=13`.
- **StandardScaler** preprocessing, matching the workflow in `KNN.ipynb`.
- **Interactive Streamlit interface** for entering patient-like feature values.
- **Class probabilities** (when supported by the saved estimator).
- **Dataset overview** with class balance, summary statistics, and a data preview.
- Clear explanations of the model output and its limitations.

## 📁 Project structure

```text
diabetes-knn/
├── app.py                      # Streamlit application
├── diabetes_knn_dataset.csv    # Dataset used by the notebook and app
├── knn_model.joblib            # Trained KNN classifier
├── KNN.ipynb                   # Model development notebook
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

Keep the CSV and model file in the same directory as `app.py` unless you update the paths in the application.

## 🧠 Model workflow

The supplied notebook follows this pipeline:

1. Read `diabetes_knn_dataset.csv`.
2. Separate the `diabetes` target from the eight predictor columns.
3. Split the data into training and test sets with `test_size=0.2`, `stratify=y`, and `random_state=42`.
4. Fit `StandardScaler` on the training features and transform both splits.
5. Train `KNeighborsClassifier(n_neighbors=13)` on the scaled training data.
6. Save the fitted KNN estimator as `knn_model.joblib`.

### Input features

| Feature | Meaning / expected input |
|---|---|
| `age` | Age in years |
| `bmi` | Body mass index |
| `glucose` | Glucose measurement (unit is not specified in the supplied files) |
| `blood_pressure` | Blood-pressure measurement (unit is not specified) |
| `insulin` | Insulin measurement (unit is not specified) |
| `cholesterol` | Cholesterol measurement (unit is not specified) |
| `family_history` | Binary indicator: `0` = no, `1` = yes |
| `physical_activity_hrs_week` | Physical activity hours per week |
| `diabetes` | Target label: `0` = negative class, `1` = positive class |

The dataset contains **1,000 rows**, eight input features, and one target column. The supplied CSV has no missing values. Its target labels are `0` and `1` (the positive class accounts for 36% of rows in this dataset).

## ⚙️ Setup

### 1. Get the project files

Place these files together in one folder:

- `app.py`
- `diabetes_knn_dataset.csv`
- `knn_model.joblib`
- `requirements.txt`

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The supplied requirements pin scikit-learn to `1.9.0`. Keep the training and inference scikit-learn versions aligned when loading a joblib model; scikit-learn does not guarantee cross-version pickle compatibility.

### 4. Launch the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) to open in your browser.

## 🖥️ Using the app

1. Open the **Predict** page.
2. Enter values for all eight input features.
3. Select whether family history is present.
4. Click **Run prediction**.
5. Review the predicted class and, if available, the model's class probability estimates.

The app also provides a dataset exploration page so you can inspect the data used by this project.

## 🔧 Preprocessing note

The notebook saves only `knn_model.joblib`; it does **not** save the fitted `StandardScaler`. KNN predictions must use the same scaling approach as training. To make the supplied artifact usable, `app.py` deterministically recreates the notebook's training split and fits a scaler on that training subset using the same split settings (`test_size=0.2`, `stratify=y`, `random_state=42`).

For a stronger deployment workflow, retrain and save the scaler and classifier together in a single scikit-learn `Pipeline`. That avoids relying on reconstruction and keeps preprocessing coupled to the model.

## 🧪 Reproducibility

- Split: 80% training / 20% test
- Stratification: enabled
- Random state: `42`
- Scaling: `StandardScaler`
- Estimator: `KNeighborsClassifier`
- Neighbors: `13`

## ⚠️ Limitations & responsible use

- The supplied data does not document measurement units, collection methodology, population, or clinical validation.
- The model reflects patterns in this dataset and may not generalize to other populations or settings.
- A probability from `predict_proba` is a model output, **not** an individual's clinically calibrated probability of having diabetes.
- Predictions can be affected by data quality, distribution shifts, and differences in measurement practices.
- Never use this app to diagnose, rule out, treat, or triage diabetes. Consult a qualified healthcare professional for medical concerns.

## 🛠️ Tech stack

Python · pandas · scikit-learn · joblib · Streamlit

---

Made for educational machine-learning exploration. 
