# =====================================================
# VALIDATION SCRIPT — SAFE & CONSISTENT
# =====================================================

import os
import json
import joblib
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# =====================================================
# CONFIG
# =====================================================
SPLIT_DIR = "data/split/t bar row"
MODEL_DIR = "models/t bar row"

EVAL_SPLIT = "test"   # "val" atau "test"

# =====================================================
# LOAD META
# =====================================================
with open(os.path.join(MODEL_DIR, "meta.json"), "r") as f:
    meta = json.load(f)

TIMESTEPS = meta["timesteps"]
FEATURES  = meta["features"]
THRESHOLD = meta["threshold"]

print("📄 META LOADED")
print("Timesteps :", TIMESTEPS)
print("Features  :", FEATURES)
print("Threshold :", THRESHOLD)

# =====================================================
# LOAD MODEL & SCALER
# =====================================================
model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "model_t_bar_row.keras")
)
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

print("✅ Model & Scaler loaded")

# =====================================================
# LOAD DATA
# =====================================================
X = np.load(os.path.join(SPLIT_DIR, EVAL_SPLIT, "X.npy"))
y = np.load(os.path.join(SPLIT_DIR, EVAL_SPLIT, "y.npy")).astype(np.int32)

assert X.ndim == 3
assert X.shape[1] == TIMESTEPS
assert X.shape[2] == FEATURES

print(f"📦 DATA {EVAL_SPLIT.upper()} :", X.shape)

# =====================================================
# NORMALIZATION (USING TRAIN SCALER)
# =====================================================
Xn = scaler.transform(X.reshape(-1, FEATURES))
Xn = Xn.reshape(-1, TIMESTEPS, FEATURES)

print("✅ Normalization applied")

# =====================================================
# PREDICTION
# =====================================================
probs = model.predict(Xn, verbose=0).ravel()
preds = (probs >= THRESHOLD).astype(np.int32)

# =====================================================
# METRICS
# =====================================================
print("\n📊 CONFUSION MATRIX")
print(confusion_matrix(y, preds))

print("\n📄 CLASSIFICATION REPORT")
print(classification_report(y, preds, digits=3))

# =====================================================
# PRECISION–RECALL DIAGNOSTIC
# =====================================================
precision, recall, thresholds = precision_recall_curve(y, probs)

print("\n📈 PRECISION–RECALL SNAPSHOT")
for p, r, t in zip(
    precision[:5],
    recall[:5],
    thresholds[:5]
):
    print(f"Threshold {t:.3f} | Precision {p:.3f} | Recall {r:.3f}")

print("\n✅ VALIDATION DONE")
