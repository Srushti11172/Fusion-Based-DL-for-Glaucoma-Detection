import os
import tensorflow as tf
import joblib
import json

MODEL_DIR = r"multimodal_train_test_results_verbose/multimodal_train_test_final_savedmodel"
SCALER_PATH = r"multimodal_train_test_results_verbose/scaler.joblib"
FEATURES_PATH = r"multimodal_train_test_results_verbose/features.json"

print(f"Checking paths...")
print(f"Model exists: {os.path.exists(MODEL_DIR)}")
print(f"Scaler exists: {os.path.exists(SCALER_PATH)}")
print(f"Features exists: {os.path.exists(FEATURES_PATH)}")

print("Loading model...")
try:
    model = tf.keras.models.load_model(MODEL_DIR)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

print("Loading scaler...")
try:
    scaler = joblib.load(SCALER_PATH)
    print("Scaler loaded successfully.")
except Exception as e:
    print(f"Error loading scaler: {e}")
