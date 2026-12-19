import argparse
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_FILE = "survey lung cancer.csv"
MODEL_FILE = "lung_cancer_knn.pkl"

FEATURES = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY",
    "PEER_PRESSURE", "CHRONIC DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "ALCOHOL CONSUMING", "COUGHING",
    "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN"
]
TARGET = "LUNG_CANCER"

def clean_data(df):
    # Remove accidental spaces in column names (the source CSV has some).
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Standardize gender labels.
    if "GENDER" in df.columns:
        df["GENDER"] = df["GENDER"].astype(str).str.strip().str.upper()
        df["GENDER"] = df["GENDER"].replace({"M": "Male", "F": "Female"})
    # In this dataset: 1 = No and 2 = Yes.
    for col in FEATURES:
        if col != "GENDER" and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(str).str.strip().str.upper()
        df[TARGET] = df[TARGET].map({"YES": 1, "NO": 0})
    return df

def build_pipeline():
    numeric_features = [c for c in FEATURES if c != "GENDER"]
    preprocessing = ColumnTransformer(
        transformers=[
            ("gender", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), ["GENDER"]),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features)
        ]
    )
    return Pipeline([
        ("preprocessing", preprocessing),
        ("knn", KNeighborsClassifier(n_neighbors=2))
    ])

def main():
    parser = argparse.ArgumentParser(description="Train KNN lung cancer classification model.")
    parser.add_argument("--data", default=DATA_FILE, help="CSV dataset path")
    parser.add_argument("--output", default=MODEL_FILE, help="Output pickle file")
    args = parser.parse_args()

    df = clean_data(pd.read_csv(args.data))
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    df = df.drop_duplicates().dropna(subset=[TARGET])
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
    print("\\nConfusion matrix:\\n", confusion_matrix(y_test, predictions))
    print("\\nClassification report:\\n", classification_report(
        y_test, predictions, target_names=["NO", "YES"], zero_division=0
    ))

    # Refit on all available rows before saving for app use.
    model.fit(X, y)
    joblib.dump({"model": model, "features": FEATURES}, args.output)
    print(f"Saved trained model to: {args.output}")

if __name__ == "__main__":
    main()
