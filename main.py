# ================================
# 🌿 Plant Disease Detection System
# ================================

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.title("🌱 About")
    st.write("""
    This application uses a deep learning model to detect plant diseases from leaf images.

    ### 📌 Instructions:
    1. Upload a plant leaf image
    2. Click **Analyze Disease**
    3. View prediction results

    Supported formats: JPG, PNG
    """)

# -------------------------------
# Title Section
# -------------------------------
st.markdown("<h1 style='text-align: center;'>🌿 Plant Disease Detection System</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center;'>Upload a plant leaf image and get instant disease prediction</h4>", unsafe_allow_html=True)
st.write("")

# -------------------------------
# Load Model (Cached)
# -------------------------------
@st.cache_resource
def load_model():
    """
    Load the trained model (cached for performance)
    """
    # TODO: Load your trained model here
    # Example:
    model = tf.keras.models.load_model("model.h5")
    # model = None
    return model

model = load_model()

# -------------------------------
# Class Labels
# -------------------------------
# TODO: Replace with your actual class labels
CLASS_NAMES = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']

# -------------------------------
# Image Preprocessing Function
# -------------------------------
def preprocess_image(image):

    # Example placeholder:
    image = image.resize((224, 224))  # adjust size to your model
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    return image

# -------------------------------
# Prediction Function
# -------------------------------
def predict(image):
    """
    Run model prediction and return label + confidence
    """
    # TODO: Run model prediction and return class label

    processed_image = preprocess_image(image)

    if model is None:
        return "Model not loaded", 0.0

    predictions = model.predict(processed_image)
    confidence = np.max(predictions)
    class_index = np.argmax(predictions)
    label = CLASS_NAMES[class_index]

    return label, confidence

# -------------------------------
# File Upload Section
# -------------------------------
st.write("### 📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose a plant leaf image...",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------
# Display Uploaded Image
# -------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
else:
    image = None

st.write("")

# -------------------------------
# Analyze Button
# -------------------------------
if st.button("🔍 Analyze Disease"):

    if image is None:
        st.warning("⚠️ Please upload an image before analyzing.")
    else:
        with st.spinner("Analyzing image... 🌱"):
            label, confidence = predict(image)

        # -------------------------------
        # Output Section
        # -------------------------------
        st.write("### 🧾 Result")

        st.success(f"**Prediction:** {label}")
        st.info(f"**Confidence:** {confidence * 100:.2f}%")

# -------------------------------
# Footer
# -------------------------------
st.write("")
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Built with ❤️ using Streamlit</p>", unsafe_allow_html=True)