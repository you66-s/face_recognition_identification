import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
print("Current working directory:", os.getcwd())
print("Python path:", sys.path)
from backend.FaceDetection import FaceDetection
import numpy as np
import tensorflow as tf

st.write("<h1 style='text-align: center;'>TP: vérification des visages</h1>", unsafe_allow_html=True)
# Create two columns
col1, col2 = st.columns(2)

with col1:
    image1 = st.file_uploader("Upload Image 1", type=["jpg", "jpeg", "png"])
    if image1:
        st.image(image1, caption="Image 1")

with col2:
    image2 = st.file_uploader("Upload Image 2", type=["jpg", "jpeg", "png"])
    if image2:
        st.image(image2, caption="Image 2")

# Add a button to compare the images
if st.button("Compare Faces"):
    if image1 is None or image2 is None:
        st.warning("Please upload both images to compare.")
    else:

        face_detector = FaceDetection()
        THRESHOLD = 1.0137

        # Process the first image
        img1 = face_detector.detect_and_preprocess_face(image1)
        if img1 is None:
            st.error("No face detected in Image 1.")
        else:
            st.success("Face detected and preprocessed in Image 1.")

        # Process the second image
        img2 = face_detector.detect_and_preprocess_face(image2)
        if img2 is None:
            st.error("No face detected in Image 2.")
        else:
            st.success("Face detected and preprocessed in Image 2.")

        # If both images are processed, compute embeddings and distance
        if img1 is not None and img2 is not None:
            embedding_1 = face_detector._FaceDetection__model.predict(img1, verbose=0)
            embedding_2 = face_detector._FaceDetection__model.predict(img2, verbose=0)
            distance = np.sum(np.square(embedding_1 - embedding_2))

            st.write(f"Calculated Distance: {distance:.4f}")
            st.write(f"Decision Threshold: {THRESHOLD:.4f}")

            if distance < THRESHOLD:
                st.success("The faces match!")
            else:
                st.error("The faces do not match.")