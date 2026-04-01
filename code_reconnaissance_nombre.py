import streamlit as st
import numpy as np
import cv2
from PIL import Image
from keras.models import load_model


model = load_model("mnist_cnn.keras")

st.title("Détection de nombre manuscrit")
col1, col2 = st.columns(2)

photo = st.camera_input("Prenez une photo d'un chiffre")

if photo is not None:
    
    image = Image.open(photo)
    image = np.array(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    contours = [c for c in contours if cv2.contourArea(c) > 80]

    image_with_boxes = image.copy()

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        margin = int(0.2 * max(w, h))
        x_new = max(x - margin, 0)
        y_new = max(y - margin, 0)
        w_new = min(w + 2 * margin, image.shape[1] - x_new)
        h_new = min(h + 2 * margin, image.shape[0] - y_new)

        cv2.rectangle(
            image_with_boxes,
            (x_new, y_new),
            (x_new + w_new, y_new + h_new),
            (0, 255, 0),
            2
        )

    st.subheader("Zones détectées")
    st.image(image_with_boxes, use_column_width=True)
    
    bounding_boxes = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        bounding_boxes.append((x, y, w, h))
    # Trier de gauche à droite
    bounding_boxes = sorted(bounding_boxes, key=lambda b: b[0])
    predicted_digits = []
    for (x, y, w, h) in bounding_boxes:
        margin = int(0.2 * max(w, h))
        x_new = max(x - margin, 0)
        y_new = max(y - margin, 0)
        w_new = min(w + 2*margin, gray.shape[1] - x_new)
        h_new = min(h + 2*margin, gray.shape[0] - y_new)
        digit = thresh[y_new:y_new+h_new, x_new:x_new+w_new]
        # Padding carré
        size = max(w_new, h_new)
        square = np.zeros((size, size), dtype=np.uint8)
        x_offset = (size - w_new) // 2
        y_offset = (size - h_new) // 2
        square[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = digit
        # Resize 28x28
        final_img = cv2.resize(square, (28, 28))
        normalized = final_img / 255.0
        input_img = normalized.reshape(1, 28, 28, 1)
        st.title('Image à prédire')
        st.image(input_img, use_column_width=True)
        prediction = model.predict(input_img)
        predicted_class = np.argmax(prediction)
        predicted_digits.append(str(predicted_class))
        # Reconstituer le nombre
        final_number = "".join(predicted_digits)
        st.markdown(
        f"""
        <div style="
            background-color:#111;
            padding:20px;
            border-radius:15px;
            text-align:center;
            border:2px solid #00FF88;
        ">
            <h1 style="color:#00FF88; font-size:60px;">
                {final_number}
            </h1>
            <p style="color:white; font-size:18px;">
                Nombre détecté
            </p>
        </div>
        """,
        unsafe_allow_html=True
        )
        confidence = float(np.max(prediction))
        st.progress(confidence)
        st.write(f"Confiance : {round(confidence*100,2)} %")
else:
    st.warning("Aucun nombre détecté.")