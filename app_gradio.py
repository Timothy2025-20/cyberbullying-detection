import gradio as gr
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

# ── Constants ──────────────────────────────────────────────
MAX_LEN = 100

# ── Load model ─────────────────────────────────────────────
print("⏳ Loading model...")
model = load_model('models/lstm_model.keras')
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
    if not text or not text.strip():
        return "⚠️ Please enter some text.", "", {}

    cleaned  = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded   = pad_sequences(sequence, maxlen=MAX_LEN,
                             padding='post', truncating='post')

    probs      = model.predict(padded, verbose=0)[0]
    pred_index = np.argmax(probs)
    pred_label = le.inverse_transform([pred_index])[0]
    confidence = float(probs[pred_index]) * 100

    # Status
    if pred_label == 'not_cyberbullying':
        status = f"✅ SAFE CONTENT\nClassification: Not Cyberbullying\nConfidence: {confidence:.2f}%"
    else:
        status = f"🚨 CYBERBULLYING DETECTED\nType: {pred_label.replace('_', ' ').title()}\nConfidence: {confidence:.2f}%"

    # All probabilities
    all_probs = {
        cls.replace('_', ' ').title(): float(prob)
        for cls, prob in zip(le.classes_, probs)
    }

    return status, pred_label.replace('_', ' ').title(), all_probs

# ── Gradio Interface ───────────────────────────────────────
with gr.Blocks(
    title="CyberGuard — Cyberbullying Detection",
    theme=gr.themes.Base(
        primary_hue="orange",
        neutral_hue="slate",
    ),
    css="""
    .gradio-container { max-width: 800px !important; margin: auto; }
    #title { text-align: center; margin-bottom: 10px; }
    #subtitle { text-align: center; color: #888; margin-bottom: 20px; }
    #status_box textarea { font-size: 1.1rem !important; font-weight: bold; }
    """
) as demo:

    gr.HTML("""
        <div id='title'>
            <h1>⚡ CyberGuard</h1>
            <h2 style='color:#ff6400'>Cyberbullying Detection System</h2>
        </div>
        <div id='subtitle'>
            <p>Powered by Bidirectional LSTM — Trained on 47,692 tweets — 80.99% Accuracy</p>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=3):
            input_text = gr.Textbox(
                label="📝 Enter text to analyze",
                placeholder="Type or paste any social media text here...",
                lines=4
            )
            analyze_btn = gr.Button("🔍 Analyze Text", variant="primary", size="lg")

        with gr.Column(scale=2):
            status_output = gr.Textbox(label="🎯 Result", lines=4, interactive=False, elem_id="status_box")
            label_output  = gr.Textbox(label="🏷️ Category", interactive=False)

    probs_output = gr.Label(label="📊 Category Probabilities", num_top_classes=6)

    gr.Examples(
        examples=[
            ["You are so stupid, nobody likes you!"],
            ["Happy birthday! Hope you have an amazing day!"],
            ["Women are inferior and should stay at home"],
            ["Your religion is fake and your god doesn't exist"],
            ["Go back to your country, you don't belong here!"],
            ["I love this sunny weather today, feeling great!"],
        ],
        inputs=input_text,
        label="💡 Quick Examples — Click to try"
    )

    gr.HTML("""
        <div style='text-align:center; margin-top:20px; color:#555; font-size:0.85rem'>
            CyberGuard · Built with RNN & LSTM · 6 Categories ·
            Age · Gender · Ethnicity · Religion · Other · Not Cyberbullying
        </div>
    """)

    analyze_btn.click(
        fn=predict,
        inputs=input_text,
        outputs=[status_output, label_output, probs_output]
    )

    input_text.submit(
        fn=predict,
        inputs=input_text,
        outputs=[status_output, label_output, probs_output]
    )

if __name__ == '__main__':
    demo.launch()