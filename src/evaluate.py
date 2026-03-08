import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

# ── Load saved data ────────────────────────────────────────
def load_artifacts():
    X_test = np.load('models/X_test.npy')
    y_test = np.load('models/y_test.npy')
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return X_test, y_test, le

# ── Plot Confusion Matrix ──────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, classes, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'{model_name} — Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f'models/{model_name}_confusion_matrix.png')
    print(f"✅ Confusion matrix saved to models/{model_name}_confusion_matrix.png")
    plt.show()

# ── Evaluate a model ───────────────────────────────────────
def evaluate_model(model_path, model_name, X_test, y_test, le):
    print(f"\n{'='*50}")
    print(f"   EVALUATING {model_name}")
    print(f"{'='*50}")

    model = load_model(model_path)
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    loss_fn = 'sparse_categorical_crossentropy'
    model.compile(loss=loss_fn, optimizer='adam', metrics=['accuracy'])
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    print(f"\n✅ {model_name} Accuracy : {accuracy * 100:.2f}%")
    print(f"✅ {model_name} Loss     : {loss:.4f}")
    print(f"\n📋 Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    plot_confusion_matrix(y_test, y_pred, le.classes_, model_name)
    return accuracy, loss

# ── Compare Both Models ────────────────────────────────────
def compare_models(rnn_acc, lstm_acc, rnn_loss, lstm_loss):
    print("\n" + "="*50)
    print("        MODEL COMPARISON SUMMARY")
    print("="*50)
    print(f"  RNN  Accuracy : {rnn_acc  * 100:.2f}%")
    print(f"  LSTM Accuracy : {lstm_acc * 100:.2f}%")
    print(f"  RNN  Loss     : {rnn_loss:.4f}")
    print(f"  LSTM Loss     : {lstm_loss:.4f}")
    print("="*50)

    # Bar chart comparison
    models     = ['RNN', 'LSTM']
    accuracies = [rnn_acc * 100, lstm_acc * 100]
    losses     = [rnn_loss, lstm_loss]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars1 = ax1.bar(models, accuracies, color=['#FF6B6B', '#4ECDC4'], width=0.4)
    ax1.set_title('Model Accuracy Comparison')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(0, 100)
    for bar, val in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.2f}%', ha='center', fontweight='bold')

    bars2 = ax2.bar(models, losses, color=['#FF6B6B', '#4ECDC4'], width=0.4)
    ax2.set_title('Model Loss Comparison')
    ax2.set_ylabel('Loss')
    for bar, val in zip(bars2, losses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.4f}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('models/model_comparison.png')
    print("\n✅ Comparison chart saved to models/model_comparison.png")
    plt.show()

# ── Main ───────────────────────────────────────────────────
if __name__ == '__main__':
    X_test, y_test, le = load_artifacts()

    rnn_acc,  rnn_loss  = evaluate_model('models/rnn_model.keras',  'RNN',  X_test, y_test, le)
    lstm_acc, lstm_loss = evaluate_model('models/lstm_model.keras', 'LSTM', X_test, y_test, le)

    compare_models(rnn_acc, lstm_acc, rnn_loss, lstm_loss)
    print("\n🎉 Evaluation Complete!")