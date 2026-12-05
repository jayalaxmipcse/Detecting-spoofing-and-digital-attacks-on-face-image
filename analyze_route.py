# Put this file in the backend folder next to app.py.
# Install: pip install opencv-python numpy
import time
import cv2
import numpy as np
from flask import Blueprint, request, jsonify

analyze_bp = Blueprint("analyze", __name__)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---- Load YOUR trained model once, here ----
# Example (Keras):  from tensorflow.keras.models import load_model
#                   model = load_model("model.h5")
# Example (PyTorch / sklearn): load your weights the same way.
model = None


def predict_spoof(face_bgr):
    """Return probability (0..1) that the face is REAL.
    Replace the body with your model's preprocessing and prediction.
    Use the same image size and scaling you used in training."""
    if model is None:
        raise RuntimeError("Model not loaded. Edit predict_spoof() in analyze_route.py.")
    # Example for a Keras model trained on 224x224 RGB images scaled to 0..1:
    # img = cv2.resize(face_bgr, (224, 224))
    # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    # return float(model.predict(img[None, ...], verbose=0)[0][0])
    raise NotImplementedError


@analyze_bp.route("/analyze", methods=["POST"])
def analyze():
    start = time.time()
    file = request.files.get("image")
    if not file:
        return jsonify(message="No image uploaded."), 400

    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(message="Could not read the image."), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return jsonify(status="no_face", message="No face found.")

    # Use the largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = img[y:y + h, x:x + w]

    try:
        p_real = predict_spoof(face)
    except Exception as e:
        return jsonify(message=str(e)), 500

    THRESHOLD = 0.60  # below this confidence -> Unable to Determine
    confidence = max(p_real, 1 - p_real)
    if confidence < THRESHOLD:
        label, reason = "unknown", "Model confidence was too low. Try a clearer, well-lit photo."
    else:
        label, reason = ("real" if p_real >= 0.5 else "spoof"), ""

    face_gray = gray[y:y + h, x:x + w]
    return jsonify(
        status="ok",
        label=label,
        confidence=round(confidence, 4),
        details=dict(
            faces_found=len(faces),
            face_size=f"{w} x {h} px",
            sharpness=round(float(cv2.Laplacian(face_gray, cv2.CV_64F).var()), 1),
            brightness=round(float(face_gray.mean()), 1),
            time_ms=int((time.time() - start) * 1000),
        ),
        reason=reason,
    )