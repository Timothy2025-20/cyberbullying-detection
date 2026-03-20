from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import re
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

app = Flask(__name__)

# ── Constants ──────────────────────────────────────────────
MAX_LEN = 100

# ── Load model and artifacts ───────────────────────────────
print("⏳ Loading model...")
model     = load_model('models/lstm_model.keras')
with open('models/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)
with open('models/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)
print("✅ Model loaded!")

# ── Clean text ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop_words = set(stopwords.words('english'))
    text = ' '.join(w for w in text.split() if w not in stop_words)
    return text

# ── Predict ────────────────────────────────────────────────
def predict(text):
    cleaned  = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded   = pad_sequences(sequence, maxlen=MAX_LEN, padding='post', truncating='post')
    probs      = model.predict(padded, verbose=0)[0]
    pred_index = np.argmax(probs)
    pred_label = le.inverse_transform([pred_index])[0]
    confidence = float(probs[pred_index]) * 100
    all_probs  = {cls: round(float(prob) * 100, 2)
                  for cls, prob in zip(le.classes_, probs)}
    return pred_label, confidence, all_probs

# ── Routes ─────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    pred_label, confidence, all_probs = predict(text)
    is_bullying = pred_label != 'not_cyberbullying'
    sorted_probs = dict(sorted(all_probs.items(),
                               key=lambda x: x[1], reverse=True))
    return jsonify({
        'prediction': pred_label,
        'confidence': round(confidence, 2),
        'is_bullying': is_bullying,
        'all_probs': sorted_probs
    })

if __name__ == '__main__':
   app.run(host="0.0.0.0", port=7860)