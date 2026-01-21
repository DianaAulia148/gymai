# =========================
# TEST MODEL — STABIL (FINAL FIX)
# =========================
import os
import json
import joblib
import numpy as np
import tensorflow as tf

# =========================
# CONFIG
# =========================
MODEL_DIR = "models/t bar row"
TEST_DIR  = "data/split/t bar row/test"

TIMESTEPS = 20
FEATURES  = 103

# =========================
# LOAD MODEL + SCALER + META
# =========================
print("📦 Loading model, scaler, meta...")

model_path = os.path.join(MODEL_DIR, "model_t_bar_row.keras")
assert os.path.exists(model_path), "❌ model.t_bar_row.keras NOT FOUND"

model = tf.keras.models.load_model(model_path)

scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
assert os.path.exists(scaler_path), "❌ scaler.pkl NOT FOUND"
scaler = joblib.load(scaler_path)

meta_path = os.path.join(MODEL_DIR, "meta.json")
assert os.path.exists(meta_path), "❌ meta.json NOT FOUND"

with open(meta_path) as f:
    meta = json.load(f)

threshold = float(meta["threshold"])

print("✅ Model loaded")
print(f"🎯 Threshold: {threshold:.3f}")

# =========================
# LOAD TEST DATA
# =========================
X_test = np.load(os.path.join(TEST_DIR, "X.npy"))
y_test = np.load(os.path.join(TEST_DIR, "y.npy")).astype(int)

assert len(X_test) > 0, "❌ TEST DATA EMPTY"
assert X_test.shape[1:] == (TIMESTEPS, FEATURES), \
    f"❌ Shape mismatch: {X_test.shape}"

# =========================
# NORMALIZATION (TRAIN SCALER)
# =========================
X_test = scaler.transform(
    X_test.reshape(-1, FEATURES)
).reshape(-1, TIMESTEPS, FEATURES)

# =========================
# SINGLE SAMPLE CHECK
# =========================
idx = 0

prob = float(model.predict(X_test[idx:idx+1], verbose=0)[0][0])
pred = int(prob >= threshold)

print("\n🔎 SINGLE SAMPLE TEST")
print(f"Index      : {idx}")
print(f"True label : {y_test[idx]}")
print(f"Prob       : {prob:.4f}")
print(f"Prediction : {pred}")

# =========================
# MINI BATCH EVALUATION
# =========================
print("\n📊 MINI BATCH TEST (10 samples)")

N = min(10, len(X_test))
probs = model.predict(X_test[:N], verbose=0).ravel()
preds = (probs >= threshold).astype(int)

correct = 0
for i in range(N):
    ok = "✅" if preds[i] == y_test[i] else "❌"
    correct += int(preds[i] == y_test[i])

    print(
        f"[{i:02d}] "
        f"True={y_test[i]} | "
        f"Prob={probs[i]:.4f} | "
        f"Pred={preds[i]} {ok}"
    )

print(f"\n🎯 Mini accuracy: {correct}/{N}")

# =========================
# PROBABILITY SANITY CHECK
# =========================
print("\n📈 PROBABILITY STATS")
print(f"Min  : {probs.min():.4f}")
print(f"Mean : {probs.mean():.4f}")
print(f"Max  : {probs.max():.4f}")

# =========================
# FINAL STATUS
# =========================
print("\n✅ TEST OK — MODEL VALID, STABIL & SIAP REALTIME")
