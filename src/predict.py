import pickle
import numpy as np
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords', quiet=True)

# ── Constants ──────────────────────────────────────────────
MAX_LEN = 100

# ── Load artifacts ─────────────────────────────────────────
def load_artifacts():
    model = load_model('models/lstm_model.keras')
    with open('models/tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, tokenizer, le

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

# ── Predict single text ────────────────────────────────────
def predict(text, model, tokenizer, le):
    cleaned  = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded   = pad_sequences(sequence, maxlen=MAX_LEN, padding='post', truncating='post')

    probs      = model.predict(padded, verbose=0)[0]
    pred_index = np.argmax(probs)
    pred_label = le.inverse_transform([pred_index])[0]
    confidence = probs[pred_index] * 100

    return pred_label, confidence, probs, le.classes_

# ── Display result ─────────────────────────────────────────
def display_result(text, pred_label, confidence, probs, classes):
    print("\n" + "="*55)
    print("         🔍 CYBERBULLYING DETECTION RESULT")
    print("="*55)
    print(f"  📝 Input Text  : {text}")
    print(f"  🏷️  Prediction  : {pred_label.upper()}")
    print(f"  🎯 Confidence  : {confidence:.2f}%")

    if pred_label == 'not_cyberbullying':
        print("  ✅ Status      : NOT CYBERBULLYING")
    else:
        print("  ⚠️  Status      : CYBERBULLYING DETECTED")

    print("\n  📊 All Category Probabilities:")
    for cls, prob in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True):
        bar = '█' * int(prob * 30)
        print(f"     {cls:<22} {prob*100:5.2f}%  {bar}")
    print("="*55)

# ── Interactive mode ───────────────────────────────────────
def run_interactive():
    print("\n" + "="*55)
    print("   🛡️  CYBERBULLYING DETECTION SYSTEM")
    print("   Powered by Bidirectional LSTM")
    print("="*55)
    print("   Type any text to analyze.")
    print("   Type 'quit' to exit.\n")

    model, tokenizer, le = load_artifacts()
    print("✅ Model loaded and ready!\n")

    while True:
        text = input("Enter text: ").strip()
        if text.lower() == 'quit':
            print("\n👋 Goodbye!")
            break
        if not text:
            print("⚠️  Please enter some text.\n")
            continue
        pred_label, confidence, probs, classes = predict(text, model, tokenizer, le)
        display_result(text, pred_label, confidence, probs, classes)
        print()

# ── Test examples ──────────────────────────────────────────
def run_tests():
    print("\n🧪 Running test predictions...\n")
    model, tokenizer, le = load_artifacts()

    test_texts = [
        "I hate people like you, go back to your country!",
        "You are so stupid and ugly, nobody likes you!",
        "Old people should not be allowed to use the internet",
        "Women are inferior and should stay at home",
        "I love this sunny weather today, feeling great!",
        "Happy birthday! Hope you have an amazing day!",
        "Your religion is fake and your god doesn't exist",
        "This homework is really difficult but I'll keep trying"
    ]

    for text in test_texts:
        pred_label, confidence, probs, classes = predict(text, model, tokenizer, le)
        display_result(text, pred_label, confidence, probs, classes)

if __name__ == '__main__':
    print("\nChoose mode:")
    print("  1 — Run test examples")
    print("  2 — Interactive mode (type your own text)")
    choice = input("\nEnter 1 or 2: ").strip()

    if choice == '1':
        run_tests()
    elif choice == '2':
        run_interactive()
    else:
        print("Invalid choice. Running tests by default...")
        run_tests()