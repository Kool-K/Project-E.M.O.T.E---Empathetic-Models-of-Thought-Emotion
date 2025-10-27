from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import librosa
import os
import traceback
import subprocess

app = Flask(__name__)
CORS(app)

# --- Load All Components ---
print("Loading model components...")
model = joblib.load('../models/emotion_classifier.joblib')
scaler = joblib.load('../models/scaler.joblib')
encoder = joblib.load('../models/label_encoder.joblib')
print("Model components loaded successfully.")

def convert_audio(input_path, output_path):
    command = ["ffmpeg", "-i", input_path, "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1", output_path, "-y"]
    try:
        subprocess.run(command, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg Error:\n{e.stderr.decode()}")
        return False

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, sr=None, res_type='kaiser_fast')
        features = np.concatenate((
            np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0),
            np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate).T,axis=0),
            np.mean(librosa.feature.melspectrogram(y=audio, sr=sample_rate).T,axis=0)
        ))
        return features
    except Exception:
        print(f"Error processing file with librosa:\n{traceback.format_exc()}")
        return None

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No audio file found'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    temp_input_path = "temp_input_audio.wav"
    temp_output_path = "temp_output_audio.wav"

    try:
        file.save(temp_input_path)
        if not convert_audio(temp_input_path, temp_output_path):
            return jsonify({'error': 'Failed to convert audio file'}), 500
        
        features = extract_features(temp_output_path)
        if features is not None:
            # Scale the features
            scaled_features = scaler.transform(features.reshape(1, -1))
            # Predict the encoded label
            encoded_prediction = model.predict(scaled_features)
            # Decode the label back to a string
            prediction = encoder.inverse_transform(encoded_prediction)
            
            return jsonify({'emotion': prediction[0]})
        else:
            return jsonify({'error': 'Could not process audio file'}), 500
    finally:
        if os.path.exists(temp_input_path):
            os.remove(temp_input_path)
        if os.path.exists(temp_output_path):
            os.remove(temp_output_path)

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=8000)