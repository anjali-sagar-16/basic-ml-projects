import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(page_title="Titanic AI App", page_icon="🚢", layout="centered")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("titanic.csv")

# Keep only needed columns
df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Convert text to number
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# ---------------- FEATURES ----------------
X = df[["Pclass", "Sex", "Age", "Fare"]]
y = df["Survived"]

# ---------------- MODEL ----------------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# ---------------- UI ----------------
st.title("🚢 Titanic Survival Prediction AI")
st.write("Enter passenger details below:")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("🎫 Passenger Class", [1, 2, 3])
    age = st.number_input("👶 Age", 1, 100, 25)

with col2:
    sex = st.selectbox("👤 Sex", ["male", "female"])
    fare = st.number_input("💰 Fare", 0.0, 500.0, 10.0)

# Convert input
sex_val = 0 if sex == "male" else 1

# ---------------- PREDICTION PART ----------------
st.markdown("---")

if st.button("🔍 Predict Survival"):

    # probability prediction
    proba = model.predict_proba([[pclass, sex_val, age, fare]])

    survive_prob = proba[0][1] * 100
    death_prob = proba[0][0] * 100

    st.markdown("### 📊 Prediction Result")

    st.write(f"✔ Survival Chance: {survive_prob:.2f}%")
    st.write(f"❌ Death Chance: {death_prob:.2f}%")

    # final decision
    if survive_prob > 50:
        st.success("✔ Likely SURVIVED")
        st.balloons()
    else:
        st.error("❌ Likely DID NOT survive")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("🚢 Titanic ML Project | Built using Streamlit + Random Forest")
