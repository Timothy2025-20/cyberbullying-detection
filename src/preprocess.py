import pandas as pd
import numpy as np
import re
import nltk
import pickle
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Download NLTK stopwords
nltk.download('stopwords')

# ── Constants ──────────────────────────────────────────────
DATA_PATH     = 'data/cyberbullying_tweets.csv'
MAX_WORDS     = 10000   # vocabulary size
MAX_LEN       = 100     # max words per tweet
TEST_SIZE     = 0.2
RANDOM_STATE  = 42

# ── 1. Load Data ───────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_PATH)
    print("✅ Dataset loaded!")
    print(f"   Shape: {df.shape}")
    print(f"\n   Columns: {list(df.columns)}")
    print(f"\n   Label distribution:\n{df['cyberbullying_type'].value_counts()}")
    return df

# ── 2. Clean Text ──────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)       # remove URLs
    text = re.sub(r'@\w+', '', text)                  # remove mentions
    text = re.sub(r'#\w+', '', text)                  # remove hashtags
    text = re.sub(r'[^a-z\s]', '', text)              # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()          # remove extra spaces
    stop_words = set(stopwords.words('english'))
    text = ' '.join(w for w in text.split() if w not in stop_words)
    return text

# ── 3. Preprocess Pipeline ─────────────────────────────────
def preprocess():
    df = load_data()

    # Clean tweets
    print("\n⏳ Cleaning tweets...")
    df['clean_tweet'] = df['tweet_text'].apply(clean_text)
    print("✅ Tweets cleaned!")

    # Encode labels
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['cyberbullying_type'])
    print(f"\n✅ Labels encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # Tokenize
    print("\n⏳ Tokenizing...")
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['clean_tweet'])
    sequences = tokenizer.texts_to_sequences(df['clean_tweet'])
    padded    = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    print("✅ Tokenization complete!")

    # Split data
    labels = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(
        padded, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"\n✅ Data split — Train: {X_train.shape}, Test: {X_test.shape}")

    # Save tokenizer and label encoder
    with open('models/tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    print("\n✅ Tokenizer and Label Encoder saved to models/")

    return X_train, X_test, y_train, y_test, le, tokenizer

# ── Run directly to test ───────────────────────────────────
if __name__ == '__main__':
    X_train, X_test, y_train, y_test, le, tokenizer = preprocess()
    print("\n🎉 Preprocessing complete and ready for training!")