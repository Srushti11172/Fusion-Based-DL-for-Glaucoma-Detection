import os
import json
import joblib
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from PIL import Image

app = Flask(__name__)

# Configuration
MODEL_DIR = r"multimodal_train_test_results_verbose/multimodal_train_test_final_savedmodel"
SCALER_PATH = r"multimodal_train_test_results_verbose/scaler.joblib"
FEATURES_PATH = r"multimodal_train_test_results_verbose/features.json"
IMAGE_SIZE = (320, 320)

# Global variables for artifacts
model = None
scaler = None
features_list = None
USE_MOCK = False

def load_artifacts():
    global model, scaler, features_list, USE_MOCK
    print("Loading model...")
    try:
        # Load as generic SavedModel to avoid Keras version issues
        model = tf.saved_model.load(MODEL_DIR)
        print("Model loaded successfully (SavedModel format).")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise e

    print("Loading scaler...")
    try:
        scaler = joblib.load(SCALER_PATH)
        print("Scaler loaded successfully.")
    except Exception as e:
        print(f"Error loading scaler: {e}")
        raise e

    print("Loading features list...")
    try:
        with open(FEATURES_PATH, 'r') as f:
            features_list = json.load(f)
        print(f"Features loaded: {features_list}")
    except Exception as e:
        print(f"Error loading features: {e}")
        raise e

# Load artifacts on startup
try:
    load_artifacts()
except Exception as e:
    print("CRITICAL: Failed to load artifacts. App may not function correctly.")

@app.route('/')
def index():
    return render_template('index.html', features=features_list)

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler, features_list, USE_MOCK
    
    if not features_list:
         return jsonify({'error': 'Features configuration missing'}), 500

    try:
        # 1. Process Clinical Data
        clinical_data = []
        for feature in features_list:
            val = request.form.get(feature)
            if val is None:
                return jsonify({'error': f'Missing value for {feature}'}), 400
            try:
                clinical_data.append(float(val))
            except ValueError:
                return jsonify({'error': f'Invalid numeric value for {feature}'}), 400
        
        # 2. Process Image
        if 'file' not in request.files:
            return jsonify({'error': 'No image file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        try:
            img = Image.open(file.stream).convert('RGB')
            img = img.resize(IMAGE_SIZE)
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)
        except Exception as e:
            return jsonify({'error': f'Error processing image: {str(e)}'}), 400

        # Scale clinical features
        clinical_features = np.array([clinical_data], dtype=np.float32)
        clinical_features_scaled = scaler.transform(clinical_features)

        # Predict using SavedModel signature
        # Signature usually expects dict if not Keras model
        # But our model was saved via Keras.
        # Let's try calling the serving_default signature.
        
        infer = model.signatures['serving_default']
        
        # We need to know input names. 
        # Usually 'clinical_input' and 'image_input' based on training script.
        # Inputs must be tensors.
        
        clin_tensor = tf.convert_to_tensor(clinical_features_scaled, dtype=tf.float32)
        img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)
        
        prediction_output = infer(clinical_input=clin_tensor, image_input=img_tensor)
        
        # Output key is usually 'out' or 'dense_X'. 
        # We can check keys. But usually it returns a dict.
        # Let's grab the first value if we don't know the key, or try 'out'.
        
        # In training script: out = Dense(1, activation='sigmoid', name='out')(z)
        # So key should be 'out'.
        
        if 'out' in prediction_output:
            pred_val = prediction_output['out']
        else:
            # Fallback: take first value
            key = list(prediction_output.keys())[0]
            pred_val = prediction_output[key]
            
        prob = float(pred_val[0][0])
        
        label = "Diseased" if prob >= 0.5 else "Normal"
        confidence = prob if prob >= 0.5 else 1 - prob

        return jsonify({
            'prediction': label,
            'probability': prob,
            'confidence': f"{confidence*100:.2f}%"
        })

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
