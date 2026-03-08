import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from preprocess import preprocess

# ── Constants ──────────────────────────────────────────────
MAX_WORDS  = 10000
MAX_LEN    = 100
EMBED_DIM  = 128
LSTM_UNITS = 128
EPOCHS     = 10
BATCH_SIZE = 64

# ── Build LSTM Model ───────────────────────────────────────
def build_lstm(num_classes):
    model = Sequential([
        Embedding(input_dim=MAX_WORDS, output_dim=EMBED_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(64)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    return model

# ── Plot Training History ──────────────────────────────────
def plot_history(history, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history['accuracy'],     label='Train Accuracy', color='green')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy',   color='red')
    ax1.set_title(f'{model_name} — Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history['loss'],     label='Train Loss', color='green')
    ax2.plot(history.history['val_loss'], label='Val Loss',   color='red')
    ax2.set_title(f'{model_name} — Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(f'models/{model_name}_history.png')
    print(f"✅ Training plot saved to models/{model_name}_history.png")
    plt.show()

# ── Train ──────────────────────────────────────────────────
def train_lstm():
    print("=" * 50)
    print("       TRAINING LSTM MODEL")
    print("=" * 50)

    # Load preprocessed data
    X_train, X_test, y_train, y_test, le, tokenizer = preprocess()
    num_classes = len(le.classes_)
    print(f"\n📊 Number of classes: {num_classes}")
    print(f"   Classes: {list(le.classes_)}")

    # Build model
    model = build_lstm(num_classes)
    print("\n📋 Model Summary:")
    model.summary()

    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint('models/lstm_model.keras', save_best_only=True, monitor='val_accuracy')

    # Train
    print("\n⏳ Training started...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # Evaluate
    print("\n⏳ Evaluating on test set...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅ LSTM Test Accuracy : {accuracy * 100:.2f}%")
    print(f"✅ LSTM Test Loss     : {loss:.4f}")

    # Plot
    plot_history(history, 'LSTM')

    # Save test data
    np.save('models/X_test.npy', X_test)
    np.save('models/y_test.npy', y_test)
    print("\n✅ Test data saved to models/")
    print("\n🎉 LSTM Training Complete!")

    return model, history, X_test, y_test

if __name__ == '__main__':
    train_lstm()