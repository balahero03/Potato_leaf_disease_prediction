"""
Potato Leaf Disease Prediction using Federated CNN Model

Model:
- Trained using Federated Learning (FedAvg)
- Multiple simulated clients
- 80–10–10 data split
- Final global model saved after federated rounds

Classes:
0 → Potato Early Blight
1 → Potato Late Blight
2 → Potato Healthy
"""

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# ==============================
# CONFIGURATION
# ==============================
MODEL_PATH = "federated_model.h5"   # output from federated training
IMG_SIZE = (224, 224)

CLASS_NAMES = {
    0: "Potato Early Blight",
    1: "Potato Late Blight",
    2: "Potato Healthy"
}

CONFIDENCE_THRESHOLD = 0.5  # safety threshold

# ==============================
# LOAD MODEL
# ==============================
print("🔄 Loading federated global model...")
model = load_model(MODEL_PATH, compile=False)
print("✅ Model loaded successfully")
print("Model input shape:", model.input_shape)

# ==============================
# PREDICTION FUNCTION
# ==============================
def predict_potato_leaf(image_path):
    """
    Predict potato leaf disease from an image file path
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and preprocess image
    img = image.load_img(image_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0   # same preprocessing as training

    # Predict
    predictions = model.predict(img_array, verbose=0)
    confidence = float(np.max(predictions))
    predicted_class = int(np.argmax(predictions))

    # Confidence-based safe prediction
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "Prediction": "Uncertain",
            "Confidence": round(confidence, 4),
            "Reason": "Low confidence – image may be unclear or out-of-distribution"
        }

    return {
        "Prediction": CLASS_NAMES[predicted_class],
        "Confidence": round(confidence, 4)
    }

# ==============================
# EXAMPLE USAGE
# ==============================
if __name__ == "__main__":
    test_image_path = r"C:\Users\hp\Desktop\projects\potato leaf disease detection system\dataset\train\Healthy\b89db9d3-a413-4781-bc88-5f6c2085ab5f___RS_HL 1909.JPG"  # change this
    result = predict_potato_leaf(test_image_path)

    print("\n🌿 Potato Leaf Disease Prediction Result")
    print("--------------------------------------")
    for key, value in result.items():
        print(f"{key}: {value}")
