import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Lung Cancer Risk Classifier", page_icon="🫁", layout="centered")

MODEL_FILE = "lung_cancer_knn.pkl"

st.title("🫁 Lung Cancer Classification")
st.write("K-Nearest Neighbors (KNN) model based on the uploaded notebook's lung-cancer survey features.")
st.warning(
    "Educational demonstration only. This model cannot diagnose lung cancer or estimate "
    "your medical risk reliably. If you have symptoms or concerns, consult a qualified clinician."
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    saved = joblib.load(MODEL_FILE)
    return saved["model"] if isinstance(saved, dict) else saved

model = load_model()

if model is None:
    st.error(f"Model file '{MODEL_FILE}' was not found.")
    st.info("First run: python train_knn.py --data \"survey lung cancer.csv\"")
    st.stop()

st.subheader("Enter survey information")
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", min_value=1, max_value=100, value=45)

st.caption("For each item, select Yes or No. The source dataset uses 1 = No and 2 = Yes.")
def yes_no(label):
    return 2 if st.selectbox(label, ["No", "Yes"], key=label) == "Yes" else 1

c1, c2 = st.columns(2)
with c1:
    smoking = yes_no("Smoking")
    yellow_fingers = yes_no("Yellow Fingers")
    anxiety = yes_no("Anxiety")
    peer_pressure = yes_no("Peer Pressure")
    chronic_disease = yes_no("Chronic Disease")
    fatigue = yes_no("Fatigue")
    allergy = yes_no("Allergy")
with c2:
    wheezing = yes_no("Wheezing")
    alcohol = yes_no("Alcohol Consuming")
    coughing = yes_no("Coughing")
    short_breath = yes_no("Shortness of Breath")
    swallowing = yes_no("Swallowing Difficulty")
    chest_pain = yes_no("Chest Pain")

input_data = pd.DataFrame([{
    "GENDER": gender,
    "AGE": age,
    "SMOKING": smoking,
    "YELLOW_FINGERS": yellow_fingers,
    "ANXIETY": anxiety,
    "PEER_PRESSURE": peer_pressure,
    "CHRONIC DISEASE": chronic_disease,
    "FATIGUE": fatigue,
    "ALLERGY": allergy,
    "WHEEZING": wheezing,
    "ALCOHOL CONSUMING": alcohol,
    "COUGHING": coughing,
    "SHORTNESS OF BREATH": short_breath,
    "SWALLOWING DIFFICULTY": swallowing,
    "CHEST PAIN": chest_pain
}])

if st.button("Predict", type="primary", use_container_width=True):
    prediction = int(model.predict(input_data)[0])
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        yes_probability = float(probabilities[list(model.classes_).index(1)]) * 100
        st.metric("Model-estimated YES probability", f"{yes_probability:.1f}%")
    if prediction == 1:
        st.error("Model output: YES (the survey pattern was classified as positive).")
    else:
        st.success("Model output: NO (the survey pattern was classified as negative).")
    st.caption("This is a machine-learning classification result, not a medical diagnosis.")

st.divider()
st.caption("Model: KNeighborsClassifier(n_neighbors=2). Train/test split: 80/20, random_state=42.")
