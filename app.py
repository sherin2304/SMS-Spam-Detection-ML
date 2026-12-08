
import streamlit as st
import pickle

# Load trained model
with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered"
)

# Custom design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f3ff, #ede9fe);
}
h1 {
    color: #5b21b6;
    text-align: center;
}
.stButton button {
    background-color: #6d28d9;
    color: white;
    border-radius: 10px;
    width: 100%;
    height: 45px;
}
</style>
""", unsafe_allow_html=True)

# Application
st.title("🛡️ SMS Spam Detector")
st.write("### Intelligent Message Classification")
st.info("Enter your SMS message below to detect spam.")

message = st.text_area(
    "Enter Your Message",
    placeholder="Type your SMS message here..."
)

if st.button("Check Message"):
    if message.strip():
        message_vector = vectorizer.transform([message])
        prediction = model.predict(message_vector)[0]

        if prediction == 1:
            st.error("⚠️ SPAM MESSAGE DETECTED!")
        else:
            st.success("✅ THIS IS A NORMAL MESSAGE")

        st.caption("Prediction generated using Machine Learning.")
    else:
        st.warning("Please enter a message first.")

st.divider()
st.caption("Powered by Python | Machine Learning | Naive Bayes")
