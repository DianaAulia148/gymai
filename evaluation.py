import os
import json
import joblib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    precision_recall_curve
)

# =========================
# CONFIG
# =========================
SPLIT_DIR = "data/split/t bar row"
MODEL_DIR = "models/t bar row"
ASSET_DIR = "assets/t bar row"

TIMESTEPS = 20
FEATURES  = 103

os.makedirs(ASSET_DIR, exist_ok=True)

# =========================
# LOAD MODEL + SCALER + META
# =========================
print("📦 Loading model, scaler & metadata...")

model_path = os.path.join(MODEL_DIR, "model_t_bar_row.keras")
if not os.path.exists(model_path):
    model_path = os.path.join(MODEL_DIR, "model.keras")

model = tf.keras.models.load_model(model_path)
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

with open(os.path.join(MODEL_DIR, "meta.json")) as f:
    meta = json.load(f)

threshold = float(meta["threshold"])

print("✅ Loaded")
print(f"🎯 Threshold: {threshold:.3f}")

# =========================
# LOAD TEST DATA
# =========================
X_test = np.load(os.path.join(SPLIT_DIR, "test", "X.npy"))
y_test = np.load(os.path.join(SPLIT_DIR, "test", "y.npy")).astype(int)

# =========================
# VALIDATE SHAPE
# =========================
assert X_test.shape[1:] == (TIMESTEPS, FEATURES), \
    f"❌ Shape mismatch: {X_test.shape}"

# =========================
# NORMALIZATION
# =========================
X_test = scaler.transform(
    X_test.reshape(-1, FEATURES)
).reshape(-1, TIMESTEPS, FEATURES)

# =========================
# PREDICTION
# =========================
probs = model.predict(X_test, verbose=0).ravel()
preds = (probs >= threshold).astype(int)

# =========================
# METRICS
# =========================
cm = confusion_matrix(y_test, preds)

roc_fpr, roc_tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(roc_fpr, roc_tpr)

baseline_acc = max(
    np.mean(y_test == 0),
    np.mean(y_test == 1)
)

metrics = {
    "accuracy": float(accuracy_score(y_test, preds)),
    "precision": float(precision_score(y_test, preds, zero_division=0)),
    "recall": float(recall_score(y_test, preds, zero_division=0)),
    "f1_score": float(f1_score(y_test, preds, zero_division=0)),
    "roc_auc": float(roc_auc),
    "baseline_accuracy": float(baseline_acc),
    "threshold": threshold,
    "num_samples": int(len(y_test))
}

with open(os.path.join(ASSET_DIR, "metrics_summary.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# =========================
# CONFUSION MATRIX (LABELED)
# =========================
plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title("Confusion Matrix (TEST)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Wrong", "Correct"])
plt.yticks([0, 1], ["Wrong", "Correct"])
plt.colorbar()

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(ASSET_DIR, "confusion_matrix.png"))
plt.close()

np.savetxt(
    os.path.join(ASSET_DIR, "confusion_matrix.csv"),
    cm,
    delimiter=",",
    fmt="%d"
)

# =========================
# TRAIN vs VAL LOSS
# =========================
history_path = os.path.join(MODEL_DIR, "history.json")

if os.path.exists(history_path):
    with open(history_path) as f:
        history = json.load(f)

    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSET_DIR, "train_val_loss.png"))
    plt.close()

# =========================
# ROC CURVE
# =========================
plt.figure()
plt.plot(roc_fpr, roc_tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (TEST)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(ASSET_DIR, "roc_curve.png"))
plt.close()

# =========================
# PRECISION-RECALL CURVE
# =========================
precision, recall, _ = precision_recall_curve(y_test, probs)

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (TEST)")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(ASSET_DIR, "precision_recall_curve.png"))
plt.close()

# =========================
# PROBABILITY DISTRIBUTION
# =========================
plt.figure()
plt.hist(probs[y_test == 0], bins=50, alpha=0.6, label="Wrong")
plt.hist(probs[y_test == 1], bins=50, alpha=0.6, label="Correct")
plt.axvline(threshold, linestyle="--", label="Threshold")
plt.xlabel("Predicted Probability")
plt.ylabel("Frequency")
plt.title("Probability Distribution (TEST)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(ASSET_DIR, "probability_distribution.png"))
plt.close()

# =========================
# REPORT
# =========================
print("\n📊 CONFUSION MATRIX")
print(cm)

print("\n📄 CLASSIFICATION REPORT")
print(classification_report(y_test, preds, digits=3, zero_division=0))

print("\n📈 METRICS SUMMARY")
for k, v in metrics.items():
    print(f"{k:>18}: {v}")

print("\n✅ EVALUATION COMPLETE")
print(f"📁 Results saved to: {ASSET_DIR}")
