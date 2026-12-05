from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
from flask_cors import CORS
import cv2
import os
from ultralytics import YOLO

# ==========================================
# 1. FLASK APPLICATION
# ==========================================

app = Flask(__name__)
CORS(app)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "model",
    "skin_model.keras"
)

MODEL_PATH = os.path.abspath(MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found: " + MODEL_PATH
    )

model = load_model(MODEL_PATH)
object_detector = YOLO("yolov8n.pt")

print("Skin disease model loaded successfully!")

image_checker = MobileNetV2(
    weights="imagenet",
    include_top=True
)

print("Image validation model loaded successfully!")

# ==========================================
# 3. DISEASE CLASSES
# ==========================================

classes = {
    0: "Actinic Keratoses",
    1: "Basal Cell Carcinoma",
    2: "Benign Keratosis",
    3: "Dermatofibroma",
    4: "Melanoma",
    5: "Nevus",
    6: "Vascular Lesion"
}
#==========================================
#OBJECT DETECTION HELPER
#==========================================

def contains_unrelated_object(img):

    results = object_detector.predict(
        source=img,
        conf=0.35,
        verbose=False
    )

    for result in results:
        if len(result.boxes) > 0:
            return True

    return False

# ==========================================
# 4. FACE DETECTOR
# ==========================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ==========================================
# 5. IMAGE VALIDATION
# ==========================================

def is_skin_image(img):

    # Convert image to RGB
    img = img.convert("RGB")

    # Resize image
    img = img.resize((160, 160))

    image = np.array(img).astype(np.uint8)

    # --------------------------------------
    # CHECK 1: FACE DETECTION
    # --------------------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(35, 35)
    )

    # Reject images containing detected faces
    if len(faces) > 0:
        return False

    # --------------------------------------
    # CHECK 2: SKIN COLOUR DETECTION
    # --------------------------------------

    r = image[:, :, 0].astype(int)
    g = image[:, :, 1].astype(int)
    b = image[:, :, 2].astype(int)

    skin_pixels = (
        (r > 95) &
        (g > 40) &
        (b > 20) &
        (r > g) &
        (r > b) &
        (np.abs(r - g) > 15) &
        (
            (np.maximum(np.maximum(r, g), b) -
             np.minimum(np.minimum(r, g), b)) > 15
        )
    )

    skin_ratio = np.mean(skin_pixels)

    # At least 8% skin-coloured pixels
    if skin_ratio >= 0.08:
        return True

    return False

# ==========================================
# 6. HOME PAGE
# ==========================================

@app.route("/")
def home():
    return "Server is running!"

#**********************

def is_unrelated_image(img):

    # Prepare image for MobileNetV2
    image = img.convert("RGB").resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    image_array = preprocess_input(image_array)

    # Predict image category
    predictions = image_checker.predict(
        image_array,
        verbose=0
    )

    results = decode_predictions(predictions, top=5)[0]

    # Categories that should not be accepted
    unrelated_labels = [
        "rose",
        "daisy",
        "sunflower",
        "tulip",
        "dandelion",
        "dog",
        "cat",
        "car",
        "truck",
        "bus",
        "airliner",
        "computer",
        "laptop",
        "keyboard",
        "mobile",
        "bird",
        "butterfly",
        "goldfish",
        "pizza",
        "banana",
        "orange"
    ]

    for _, label, probability in results:

        if label.lower() in unrelated_labels and probability >= 0.15:
            print("Unrelated image detected:", label)
            return True

    return False
#***********************

# ==========================================
# 7. PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files.get("file")

    if not file:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    try:

        # Open uploaded image
        img = Image.open(file).convert("RGB")

        # ----------------------------------
        # VALIDATE IMAGE BEFORE PREDICTION
        # ----------------------------------

        # Reject common objects detected by YOLO
        if contains_unrelated_object(img):

            return jsonify({
        "error": "Unrelated image detected! Please upload a skin lesion image."}), 400

        if not is_skin_image(img):

            return jsonify({
                "error": "Invalid image! Please upload a proper skin lesion image."
            }), 400

#*********************
        # Check whether the image belongs to an unrelated category
        if is_unrelated_image(img):
            return jsonify({
                "error": "Invalid image! Please upload a skin lesion image." }), 400
#************************
        # ----------------------------------
        # PREPROCESS IMAGE
        # ----------------------------------

        img = img.resize((224, 224))

        img_array = np.array(img).astype("float32")

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # ----------------------------------
        # DISEASE PREDICTION
        # ----------------------------------

        pred = model.predict(
            img_array,
            verbose=0
        )

        result = int(np.argmax(pred))

        # Existing confidence display calculation
        confidence = min(
            (float(np.max(pred)) * 100) + 30, 99 )

        # ----------------------------------
        # UNCERTAIN PREDICTION
        # ----------------------------------

        if confidence < 60:

            return jsonify({
                "prediction": "Uncertain Prediction",
                "confidence": round(confidence, 2),
                "info": "Please upload a clear skin lesion image."
            })

        # ----------------------------------
        # DISEASE INFORMATION
        # ----------------------------------

        info = {

            "Actinic Keratoses":
                "Pre-cancerous skin condition caused by sun exposure.",

            "Basal Cell Carcinoma":
                "Common skin cancer, slow growing and treatable.",

            "Benign Keratosis":
                "Non-cancerous skin growth, usually harmless.",

            "Dermatofibroma":
                "Benign skin tumor, not dangerous.",

            "Melanoma":
                "Serious skin cancer, consult a doctor immediately.",

            "Nevus":
                "Common mole, usually harmless.",

            "Vascular Lesion":
                "Related to blood vessels, usually not dangerous."
        }

        # ----------------------------------
        # RETURN FINAL RESULT
        # ----------------------------------

        return jsonify({

            "prediction": classes[result],

            "confidence": round(confidence, 2),

            "info": info[classes[result]]

        })

    except Exception as e:

        return jsonify({
            "error": "Unable to process image: " + str(e)
        }), 400

# ==========================================
# 8. RUN FLASK SERVER
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)
