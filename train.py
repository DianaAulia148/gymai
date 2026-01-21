# =========================
# TRAIN — STABIL & REALISTIS (FINAL FIX)
# =========================
import os
import json
import joblib
import random
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

# =========================
# SEED (REPRODUCIBLE)
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# CONFIG
# =========================
SPLIT_DIR = "data/split/push-up"
MODEL_DIR = "models/push-up"

TIMESTEPS = 20
FEATURES  = 103
BATCH_SIZE = 32
EPOCHS = 40

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================
# LOAD DATA
# =========================
def load_split(name):
    X = np.load(os.path.join(SPLIT_DIR, name, "X.npy"))
    y = np.load(os.path.join(SPLIT_DIR, name, "y.npy")).astype(int)
    return X, y

X_train, y_train = load_split("train")
X_val,   y_val   = load_split("val")
X_test,  y_test  = load_split("test")

print("📦 Dataset Loaded")
print("Train:", X_train.shape)
print("Val  :", X_val.shape)
print("Test :", X_test.shape)

# =========================
# NORMALIZATION (FIT TRAIN ONLY)
# =========================
scaler = StandardScaler()
scaler.fit(X_train.reshape(-1, FEATURES))

def normalize(X):
    return scaler.transform(
        X.reshape(-1, FEATURES)
    ).reshape(-1, TIMESTEPS, FEATURES)

X_train = normalize(X_train)
X_val   = normalize(X_val)
X_test  = normalize(X_test)

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# =========================
# DATA AUGMENTATION (REALISTIS)
# =========================
def augment_sequence(X, noise_std=0.03, time_shift=2):
    X_aug = X.copy()
    X_aug += np.random.normal(0, noise_std, X_aug.shape)

    for i in range(len(X_aug)):
        shift = np.random.randint(-time_shift, time_shift + 1)
        X_aug[i] = np.roll(X_aug[i], shift, axis=0)

    return X_aug

X_train_aug = augment_sequence(X_train)
X_train = np.concatenate([X_train, X_train_aug], axis=0)
y_train = np.concatenate([y_train, y_train], axis=0)

# =========================
# CLASS WEIGHT (CLIPPED)
# =========================
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weight = {
    0: float(min(weights[0], 2.0)),
    1: float(min(weights[1], 2.0))
}

print("⚖️ Class weight (clipped):", class_weight)

# =========================
# MODEL (STABIL)
# =========================
model = Sequential([
    LSTM(
        48,
        input_shape=(TIMESTEPS, FEATURES),
        kernel_regularizer=l2(5e-5)
    ),
    Dropout(0.3),

    Dense(
        16,
        activation="relu",
        kernel_regularizer=l2(5e-5)
    ),
    Dropout(0.3),

    Dense(1, activation="sigmoid")
])

# =========================
# COMPILE
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        patience=4,
        factor=0.5,
        min_lr=1e-5
    )
]

# =========================
# TRAIN
# =========================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# =========================
# SAVE HISTORY (JSON SAFE) 🔥 FIX UTAMA
# =========================
safe_history = {
    k: [float(v) for v in vals]
    for k, vals in history.history.items()
}

with open(os.path.join(MODEL_DIR, "history.json"), "w") as f:
    json.dump(safe_history, f, indent=2)

print("📈 History saved (JSON safe)")

# =========================
# THRESHOLD TUNING (VALIDATION)
# =========================
val_probs = model.predict(X_val, verbose=0).ravel()
precision, recall, thresholds = precision_recall_curve(y_val, val_probs)

f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-6)
best_threshold = float(thresholds[np.argmax(f1)])

# ⛔ CLIP AGAR REALTIME STABIL
best_threshold = float(np.clip(best_threshold, 0.3, 0.7))

print(f"\n🎯 Best Threshold (CLIPPED): {best_threshold:.4f}")

# =========================
# FINAL TEST (ONLY CONFUSION MATRIX + REPORT)
# =========================
test_probs = model.predict(X_test, verbose=0).ravel()
test_preds = (test_probs >= best_threshold).astype(int)

print("\n📊 CONFUSION MATRIX (TEST)")
print(confusion_matrix(y_test, test_preds))

print("\n📄 CLASSIFICATION REPORT (TEST)")
print(classification_report(y_test, test_preds, digits=3))

# =========================
# SAVE MODEL + META
# =========================
model.save(os.path.join(MODEL_DIR, "model_pushup.keras"))

with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
    json.dump(
        {
            "timesteps": TIMESTEPS,
            "features": FEATURES,
            "threshold": best_threshold,
            "note": "stabilized + label smoothing + clipped threshold"
        },
        f,
        indent=2
    )

print("\n✅ TRAINING SELESAI — MODEL SIAP REALTIME")
