import os
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

# =========================
# CONFIG
# =========================
DATASET_DIR = "data/dataset/t bar row"
SPLIT_DIR   = "data/split/t bar row"

TRAIN_SIZE = 0.7
VAL_SIZE   = 0.15
TEST_SIZE  = 0.15

RANDOM_STATE = 42

assert abs(TRAIN_SIZE + VAL_SIZE + TEST_SIZE - 1.0) < 1e-6

# =========================
# CREATE FOLDERS
# =========================
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(SPLIT_DIR, split), exist_ok=True)

# =========================
# LOAD DATA
# =========================
X = np.load(os.path.join(DATASET_DIR, "X.npy"))
y = np.load(os.path.join(DATASET_DIR, "y.npy"))
groups = np.load(os.path.join(DATASET_DIR, "video_id.npy"))

print("📦 Dataset loaded")
print("X:", X.shape)
print("y:", y.shape)
print("video_id:", groups.shape)

# =========================
# VALIDATION
# =========================
if len(np.unique(groups)) < 3:
    raise RuntimeError("❌ Video terlalu sedikit untuk split aman")

# =========================
# TRAIN vs TEMP (GROUP SPLIT)
# =========================
gss = GroupShuffleSplit(
    n_splits=1,
    train_size=TRAIN_SIZE,
    random_state=RANDOM_STATE
)

train_idx, temp_idx = next(gss.split(X, y, groups))

X_train, y_train = X[train_idx], y[train_idx]
X_temp, y_temp = X[temp_idx], y[temp_idx]
groups_temp = groups[temp_idx]

# =========================
# VAL vs TEST (GROUP SPLIT)
# =========================
val_ratio = VAL_SIZE / (VAL_SIZE + TEST_SIZE)

gss2 = GroupShuffleSplit(
    n_splits=1,
    train_size=val_ratio,
    random_state=RANDOM_STATE
)

val_idx, test_idx = next(gss2.split(X_temp, y_temp, groups_temp))

X_val, y_val = X_temp[val_idx], y_temp[val_idx]
X_test, y_test = X_temp[test_idx], y_temp[test_idx]

# =========================
# SAVE
# =========================
np.save(os.path.join(SPLIT_DIR, "train", "X.npy"), X_train)
np.save(os.path.join(SPLIT_DIR, "train", "y.npy"), y_train)

np.save(os.path.join(SPLIT_DIR, "val", "X.npy"), X_val)
np.save(os.path.join(SPLIT_DIR, "val", "y.npy"), y_val)

np.save(os.path.join(SPLIT_DIR, "test", "X.npy"), X_test)
np.save(os.path.join(SPLIT_DIR, "test", "y.npy"), y_test)

# =========================
# INFO
# =========================
def dist(name, labels):
    u, c = np.unique(labels, return_counts=True)
    print(f"{name}:", dict(zip(u, c)))

print("\n✅ SPLIT DATASET AMAN (VIDEO-LEVEL)")
print("Train:", X_train.shape)
print("Val  :", X_val.shape)
print("Test :", X_test.shape)

print("\n📊 Distribusi kelas:")
dist("Train", y_train)
dist("Val", y_val)
dist("Test", y_test)
