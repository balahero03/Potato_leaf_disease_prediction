import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Hide TF warnings

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
print("⏳ Initializing AI Engine... (This may take 30-60 seconds)")
import tensorflow as tf

app = FastAPI()

# Enable CORS so the React frontend can talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration matching the original project
MODEL_PATH = "federated_model.h5"
IMG_SIZE = (224, 224)
# Correct Alphabetical Class Mapping (E -> H -> L)
CLASS_NAMES = {
    0: "Potato Early Blight",
    1: "Potato Healthy",
    2: "Potato Late Blight"
}

DESCRIPTIONS = {
    "Potato Early Blight": "Early blight is caused by the fungus Alternaria solani. It appears as small, dark spots on older leaves. Treat with fungicides and improve air circulation.",
    "Potato Healthy": "Your potato leaf is healthy! No signs of fungal or water mold infection detected.",
    "Potato Late Blight": "Late blight is a serious disease caused by Phytophthora infestans. It can destroy crops rapidly in wet weather. Immediate action with specialized fungicides is recommended."
}

# Global variable for model
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        print(f"🔄 Loading model from {MODEL_PATH}...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print("✅ Model loaded successfully")
    else:
        print(f"❌ Error: Model file not found at {MODEL_PATH}")

def read_file_as_image(data) -> np.ndarray:
    # Open image, convert to RGB, and resize using Lanczos for better quality
    img = Image.open(BytesIO(data)).convert('RGB')
    img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    return np.array(img)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not loaded"}
    
    # Read and preprocess image
    contents = await file.read()
    image = read_file_as_image(contents)
    
    # Normalize pixel values (0 to 1)
    img_batch = np.expand_dims(image, 0)
    img_batch = img_batch.astype(np.float32) / 255.0
    
    # Predict
    predictions = model.predict(img_batch, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    prediction_name = CLASS_NAMES[predicted_class_idx]
    
    # Debug info in console
    print(f"--- New Prediction ---")
    print(f"File: {file.filename}")
    print(f"Scores: {predictions[0]}")
    print(f"Final: {prediction_name} ({confidence:.2%})")
    
    return {
        "prediction": prediction_name,
        "confidence": float(confidence),
        "description": DESCRIPTIONS[prediction_name]
    }

if __name__ == "__main__":
    uvicorn.run(app, host='127.0.0.1', port=8000)
