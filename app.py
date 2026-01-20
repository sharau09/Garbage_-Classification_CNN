import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Garbage Classification AI",
    page_icon="♻️",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #e0f7fa, #ffffff);
}

.main-card {
    background: rgba(255, 255, 255, 0.9);
    padding: 30px;
    border-radius: 20px;
    box-shadow: 0px 8px 25px rgba(0,0,0,0.12);
}

.title {
    text-align: center;
    font-size: 44px;
    font-weight: 800;
    color: #1b5e20;
}

.subtitle {
    text-align: center;
    font-size: 16px;
    color: #555;
    margin-bottom: 20px;
}

.upload-box {
    border: 2px dashed #81c784;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: #2e7d32;
    font-weight: 500;
}

.footer {
    text-align: center;
    font-size: 12px;
    color: #777;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("garbage_classifier.h5")

model = load_model()

classes = ['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Trash']

# ---------------- UI HEADER ----------------
st.markdown('<div class="title">♻️ Garbage Classification AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered waste classification using Deep Learning</div>', unsafe_allow_html=True)

st.markdown('<div class="main-card">', unsafe_allow_html=True)

# ---------------- FILE UPLOADER ----------------
st.markdown('<div class="upload-box">📤 Upload a garbage image (JPG / PNG)</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = np.array(image)
    img = cv2.resize(img, (160, 160))
    img = img / 255.0
    img = np.reshape(img, (1, 160, 160, 3))

    if st.button("🔍 Classify Garbage"):
        prediction = model.predict(img)[0]
        top3 = np.argsort(prediction)[-3:][::-1]

        st.success("✅ Prediction Results")

        # --------- BAR CHART ----------
        fig, ax = plt.subplots()
        labels = [classes[i] for i in top3]
        values = [prediction[i] * 100 for i in top3]

        ax.barh(labels, values)
        ax.set_xlabel("Confidence (%)")
        ax.set_xlim(0, 100)

        for i, v in enumerate(values):
            ax.text(v + 1, i, f"{v:.1f}%", va='center')

        st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="footer">Built with TensorFlow • MobileNet • Streamlit</div>', unsafe_allow_html=True)
