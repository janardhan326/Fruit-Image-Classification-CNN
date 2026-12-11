
# ==========================================
# FRUIT IMAGE CLASSIFICATION USING CNN
# STREAMLIT WEB APPLICATION
# ==========================================

import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="Fruit Classification",
    page_icon="🍎",
    layout="centered"
)

# 2. FRUIT CLASSES

ClassNames = ["apple", "banana", "mango", "orange", "grape"]

# 3. LOAD TRAINED MODEL

@st.cache_resource
def load_fruit_model():
    return load_model("FruitClassifierV1.keras")

model = load_fruit_model()

# 4. WEBSITE TITLE

st.title("🍎 Fruit Image Classification")
st.write("Upload a fruit image to identify the fruit using CNN.")

st.divider()

# 5. UPLOAD IMAGE

uploaded_file = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png"]
)

# 6. PROCESS AND PREDICT

if uploaded_file is not None:

    # Read uploaded image
    image_bytes = np.asarray(
        bytearray(uploaded_file.getvalue()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Invalid image. Please upload another image.")

    else:

        # Convert BGR to RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Display uploaded image
        st.image(
            image,
            caption="Uploaded Fruit Image",
            width=300
        )

        # Resize image
        resized_image = cv2.resize(
            image,
            (64, 64)
        )

        # Normalize image
        resized_image = resized_image / 255.0

        # Prepare image for prediction
        input_image = np.expand_dims(
            resized_image,
            axis=0
        )

        # Predict fruit
        prediction = model.predict(
            input_image,
            verbose=0
        )

        # Find highest probability
        index = np.argmax(prediction)

        fruit = ClassNames[index]

        confidence = float(prediction[0][index]) * 100

        # Display result
        st.success("Fruit Detected: " + fruit.upper())

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # Display all fruit probabilities
        st.subheader("Prediction Details")

        for i, name in enumerate(ClassNames):

            probability = float(prediction[0][i]) * 100

            st.write(name.capitalize())

            st.progress(int(probability))

            st.write(f"{probability:.2f}%")

        st.divider()

        st.caption(
            "Fruit Classification using Convolutional Neural Network (CNN)"
        )

else:

    st.info("Please upload an image to start fruit classification.")

# ==========================================
# END OF STREAMLIT APPLICATION
# ==========================================
