import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import os

# 1. SETUP
DATASET_PATH = "dataset/train" # Points to your local train folder
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

print("🔍 Loading dataset...")
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2, horizontal_flip=True, rotation_range=20)

train_gen = datagen.flow_from_directory(
    DATASET_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', subset='training'
)

val_gen = datagen.flow_from_directory(
    DATASET_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', subset='validation'
)

print(f"✅ Classes found: {train_gen.class_indices}")

# 2. BUILD MODEL (Transfer Learning)
print("🧠 Building Advanced Model...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False # Initial training only on top layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. TRAINING
print("🚀 Starting Refined Training...")
model.fit(train_gen, validation_data=val_gen, epochs=10)

# 4. SAVE
model.save("better_potato_model.h5")
print("🎉 Success! Saved as 'better_potato_model.h5'")
