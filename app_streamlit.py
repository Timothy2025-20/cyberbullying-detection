import streamlit as st
import pickle
import numpy as np
import re
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk
from nltk.corpus import stopwords

# Download NLTK data (only once)
@st.cache_resource
def download_nltk_data():
    nltk.download('stopwords', quiet=True)

# ── Constants ──────────────────────────────────────────────
MAX_LEN = 100

# ── Load model (cached) ────────────────────────────────────
@st.cache_resource
def load_models():
    download_nltk_data()
    print("⏳ Loading model...")
    model = load_model('models/lstm_model.keras')
    with open('models/tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    print("✅ Model loaded!")
    return model, tokenizer, le

# Load everything
model, tokenizer, le = load_models()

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
    
    cleaned = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=MAX_LEN,
                           padding='post', truncating='post')
    
    probs = model.predict(padded, verbose=0)[0]
    pred_index = np.argmax(probs)
    pred_label = le.inverse_transform([pred_index])[0]
    confidence = float(probs[pred_index]) * 100
    
    # Status message
    if pred_label == 'not_cyberbullying':
        status = f"✅ SAFE CONTENT\nClassification: Not Cyberbullying\nConfidence: {confidence:.2f}%"
        status_emoji = "✅"
    else:
        status = f"🚨 CYBERBULLYING DETECTED\nType: {pred_label.replace('_', ' ').title()}\nConfidence: {confidence:.2f}%"
        status_emoji = "🚨"
    
    # Category display name
    category_name = pred_label.replace('_', ' ').title()
    
    # All probabilities
    all_probs = {
        cls.replace('_', ' ').title(): float(prob)
        for cls, prob in zip(le.classes_, probs)
    }
    
    return status, category_name, all_probs, confidence, status_emoji

# ── Streamlit UI ───────────────────────────────────────────
st.set_page_config(
    page_title="CyberGuard — Cyberbullying Detection",
    page_icon="⚡",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        margin-bottom: 20px;
    }
    .main-header h1 {
        font-size: 3rem;
        color: #ff6400;
    }
    .main-header h2 {
        font-size: 1.5rem;
        color: #888;
    }
    .result-safe {
        background-color: #1e4d2b;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00ff00;
    }
    .result-bully {
        background-color: #4d1e1e;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #ff0000;
    }
    .confidence {
        font-size: 1.2rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="main-header">
        <h1>⚡ CyberGuard</h1>
        <h2>Cyberbullying Detection System</h2>
        <p>Powered by Bidirectional LSTM — Trained on 47,692 tweets — 80.99% Accuracy</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# Two columns layout
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📝 Enter text to analyze")
    input_text = st.text_area(
        "Type or paste any social media text here:",
        height=150,
        placeholder="e.g. You are so stupid, nobody likes you!"
    )
    
    analyze_btn = st.button("🔍 Analyze Text", type="primary", use_container_width=True)
    
    # Examples section
    st.markdown("---")
    st.markdown("### 💡 Quick Examples")
    
    examples = [
        "You are so stupid, nobody likes you!",
        "Happy birthday! Hope you have an amazing day!",
        "Women are inferior and should stay at home",
        "Your religion is fake and your god doesn't exist",
        "Go back to your country, you don't belong here!",
        "I love this sunny weather today, feeling great!"
    ]
    
    # Create example buttons in rows
    for i in range(0, len(examples), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(examples):
                if col.button(examples[i + j][:30] + "...", key=f"example_{i+j}", use_container_width=True):
                    input_text = examples[i + j]
                    st.rerun()

with col2:
    st.subheader("🎯 Analysis Result")
    
    if analyze_btn and input_text:
        with st.spinner("Analyzing text..."):
            status, category, probabilities, confidence, emoji = predict(input_text)
        
        # Display result based on classification
        if "CYBERBULLYING" in status:
            st.markdown(f'<div class="result-bully">', unsafe_allow_html=True)
            st.error(status)
            st.markdown(f'</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-safe">', unsafe_allow_html=True)
            st.success(status)
            st.markdown(f'</div>', unsafe_allow_html=True)
        
        # Display category
        st.subheader("🏷️ Category")
        st.info(f"**{category}**")
        
        # Display confidence meter
        st.subheader("📊 Confidence Level")
        st.progress(confidence / 100)
        st.caption(f"{confidence:.2f}% confidence")
        
        # Display all probabilities as a bar chart
        st.subheader("📊 Category Probabilities")
        
        # Prepare data for chart
        import pandas as pd
        prob_df = pd.DataFrame({
            'Category': list(probabilities.keys()),
            'Probability': [p * 100 for p in probabilities.values()]
        })
        
        st.bar_chart(prob_df.set_index('Category'))
        
    elif analyze_btn and not input_text:
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        st.info("👈 Enter text and click 'Analyze Text' to see results")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align:center; color:#888; font-size:0.85rem'>
        CyberGuard · Built with RNN & LSTM · 6 Categories ·<br>
        Age · Gender · Ethnicity · Religion · Other · Not Cyberbullying
    </div>
""", unsafe_allow_html=True)