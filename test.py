
import streamlit as st
import pandas as pd
import joblib
import numpy as np


@st.cache_resource
def load_model():
    model = joblib.load("fake_profile_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

st.set_page_config(page_title="Fake Profile Detector", page_icon="🤖", layout="centered")


st.title("🤖 Fake Profile Detection System")
st.markdown("""
This AI-powered system predicts whether a **social media profile** is *fake* or *real*
based on input parameters such as username structure, bio details, followers, and posts.
""")

st.divider()

st.header("🧾 Enter Profile Details")

col1, col2 = st.columns(2)

with col1:
    profile_pic = st.selectbox("Profile Picture Present?", ["Yes", "No"])
    username_len = st.number_input("Numbers / Length of Username", min_value=0.0, max_value=50.0, value=5.0)
    fullname_words = st.number_input("Fullname Words", min_value=0, max_value=10, value=2)
    fullname_nums_len = st.number_input("Nums / Length of Fullname", min_value=0.0, max_value=50.0, value=0.4)
    name_eq_username = st.selectbox("Name same as Username?", ["Yes", "No",])

with col2:
    desc_len = st.number_input("Description Length", min_value=0, max_value=1000, value=150)
    external_url = st.selectbox("Has External URL?", ["Yes", "No"])
    private = st.selectbox("Private Account?", ["Yes", "No"])
    posts = st.number_input("#Posts", min_value=0, max_value=10000, value=25)
    followers = st.number_input("#Followers", min_value=0, max_value=1000000, value=300)
    follows = st.number_input("#Follows", min_value=0, max_value=1000000, value=150)

st.divider()


if st.button("🔍 Predict"):
    # Convert categorical to binary
    def bin_encode(val): return 1 if val.lower() == "yes" else 0

    input_data = [[
        bin_encode(profile_pic),
        username_len,
        fullname_words,
        fullname_nums_len,
        bin_encode(name_eq_username),
        desc_len,
        bin_encode(external_url),
        bin_encode(private),
        posts,
        followers,
        follows
    ]]


    cols = [
        "profile pic", "nums/length username", "fullname words", "nums/length fullname",
        "name==username", "description length", "external URL", "private",
        "posts", "followers", "follows"
    ]

    input_df = pd.DataFrame(input_data, columns=cols)

 
    scaled_input = scaler.transform(input_df)

 
    prediction = model.predict(scaled_input)[0]
    prob = model.predict_proba(scaled_input)[0][1]

    
    st.subheader("🧠 Prediction Result:")
    if prediction == 1:
        st.error(f"⚠️ This profile is predicted to be **FAKE** ({prob*100:.2f}% confidence).")
    else:
        st.success(f"✅ This profile is predicted to be **REAL** ({(1-prob)*100:.2f}% confidence).")

st.markdown("""
---
👨‍💻 **Developed by:** Vara Johnpal
🎓 Bharath Institute of Higher Education and Research  
🧠 Powered by Random Forest + Streamlit  
""")
