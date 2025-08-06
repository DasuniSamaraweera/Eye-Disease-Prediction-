import streamlit as st
import tensorflow as tf
try:
    from tensorflow.keras.applications import MobileNetV3Large, preprocess_input
except ImportError as e:
    st.error(f"Failed to import tensorflow.keras.applications: {e}. Please ensure TensorFlow 2.20.0 is installed correctly.")
    st.stop()
import numpy as np
from PIL import Image
import os
import logging

# Set up logging for debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page configuration
st.set_page_config(page_title="Eye Disease Prediction", page_icon="👁️", layout="centered")

# App title and description
st.title("👁️ Eye Disease Prediction App")
st.markdown("""
Upload an eye scan image to predict whether it shows signs of CNV, DME, DRUSEN, or NORMAL conditions.
The model uses a pre-trained MobileNetV3Large neural network for classification.
""")

# Log TensorFlow version and environment
logger.info(f"TensorFlow version: {tf.__version__}")
logger.info(f"Python environment: {os.environ.get('VIRTUAL_ENV', 'No virtual environment')}")

# Load the trained model
@st.cache_resource
def load_model():
    try:
        logger.info("Loading model from Trained_Model.keras")
        if not os.path.exists("Trained_Model.keras"):
            raise FileNotFoundError("Trained_Model.keras not found in the current directory")
        model = tf.keras.models.load_model("Trained_Model.keras")
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        st.error(f"Failed to load model: {e}. Please ensure 'Trained_Model.keras' is in the same directory.")
        return None

model = load_model()

if model is None:
    st.stop()

# Define class names
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# File uploader for image
uploaded_file = st.file_uploader("Choose an eye scan image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        if image.mode != 'RGB':
            logger.info("Converting image to RGB")
            image = image.convert('RGB')
        st.image(image, caption="Uploaded Eye Scan", use_column_width=True)

        # Preprocess the image
        logger.info("Preprocessing image")
        image = image.resize((224, 224))  # Resize to model input size
        img_array = np.array(image)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        img_array = preprocess_input(img_array)  # Apply MobileNetV3 preprocessing

        # Make prediction
        with st.spinner("Predicting..."):
            logger.info("Running prediction")
            preds = model.predict(img_array)
            predicted_class = class_names[np.argmax(preds)]
            confidence = np.max(preds) * 100
            logger.info(f"Prediction: {predicted_class}, Confidence: {confidence:.2f}%")

        # Display results
        st.subheader("Prediction Results")
        st.write(f"**Predicted Condition**: {predicted_class}")
        st.write(f"**Confidence**: {confidence:.2f}%")

        # Display confidence scores for all classes
        st.subheader("Confidence Scores for All Classes")
        for i, class_name in enumerate(class_names):
            st.write(f"{class_name}: {preds[0][i]*100:.2f}%")

    except Exception as e:
        logger.error(f"Error processing image or making prediction: {e}")
        st.error(f"Error processing image: {e}. Please ensure the image is valid and try again.")

else:
    st.info("Please upload an image to get a prediction.")

# Footer
st.markdown("---")
st.markdown(f"Built with Streamlit and TensorFlow {tf.__version__} | Model trained on eye disease dataset")
st.markdown("If you encounter issues, ensure TensorFlow 2.20.0 is installed and the correct Python environment is selected in PyCharm.")