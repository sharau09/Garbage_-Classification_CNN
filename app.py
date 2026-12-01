import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title='Garbage Classification AI', page_icon='♻️', layout='centered')
st.title('♻️ Garbage Classification AI')
st.caption('Six-class image-classification demo using the committed Keras model.')

MODEL_PATH = Path(__file__).resolve().parent / 'garbage_classifier.h5'
CLASSES = ['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Trash']

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Model file not found: {MODEL_PATH}')
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

try:
    model = load_model()
except Exception as exc:
    st.error(f'Unable to load model: {exc}')
    st.stop()

uploaded = st.file_uploader('Upload a JPG or PNG image', type=['jpg', 'jpeg', 'png'])
if uploaded:
    try:
        image = Image.open(uploaded).convert('RGB')
        st.image(image, caption='Uploaded image', use_container_width=True)
    except (UnidentifiedImageError, OSError):
        st.error('The uploaded file is not a valid image.')
        st.stop()

    if st.button('Classify image'):
        resized = image.resize((160, 160))
        batch = np.asarray(resized, dtype=np.float32) / 255.0
        batch = np.expand_dims(batch, axis=0)
        try:
            probabilities = np.asarray(model.predict(batch, verbose=0)[0], dtype=float)
            if probabilities.shape[0] != len(CLASSES):
                st.error(f'Model returned {len(probabilities)} classes; expected {len(CLASSES)}. Check training class order.')
                st.stop()
            top = np.argsort(probabilities)[-3:][::-1]
            st.subheader('Top predictions')
            for index in top:
                st.write(f'**{CLASSES[index]}** — {probabilities[index] * 100:.1f}%')
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.barh([CLASSES[i] for i in top][::-1], [probabilities[i] * 100 for i in top][::-1])
            ax.set_xlim(0, 100)
            ax.set_xlabel('Model score (%)')
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption('Scores are model outputs, not calibrated probabilities. Check the object manually before sorting waste.')
        except Exception as exc:
            st.error(f'Prediction failed: {exc}')
