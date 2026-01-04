import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Titanic Survival", page_icon="🚢")

st.title("🚢 Titanic Survival Prediction")

# ---------- Load Models ----------
@st.cache_resource
def load_models():
    with open("random_forest_titanic.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("bagging_titanic.pkl", "rb") as f:
        bag = pickle.load(f)
    with open("adaboost_titanic.pkl", "rb") as f:
        ada = pickle.load(f)
    with open("sex_label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return rf, bag, ada, le

rf_model, bagging_model, adaboost_model, le = load_models()

# ---------- Model Selector ----------
model_name = st.selectbox(
    "Choose Model",
    ["Random Forest", "Bagging", "AdaBoost"]
)

model = {
    "Random Forest": rf_model,
    "Bagging": bagging_model,
    "AdaBoost": adaboost_model
}[model_name]

# ---------- Inputs ----------
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 1, 80, 25)
sibsp = st.number_input("Siblings / Spouses", 0, 10, 0)
parch = st.number_input("Parents / Children", 0, 10, 0)
fare = st.slider("Fare", 0.0, 600.0, 32.0)

# ---------- Predict ----------
if st.button("Predict"):
    sex_encoded = le.transform([sex])[0]

    input_df = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex_encoded,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare
    }])

    pred = model.predict(input_df)[0]

    if pred == 1:
        st.success("🎉 Passenger Survived")
    else:
        st.error("💀 Passenger Did Not Survive")
