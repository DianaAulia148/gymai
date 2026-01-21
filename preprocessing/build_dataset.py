import os
import numpy as np
import pandas as pd
from sklearn.utils import shuffle

# =========================
# CONFIG
# =========================
PROCESSED_DIR = "data/processed"
DATASET_DIR   = "data/dataset/t bar row"

TARGET_EXERCISE = "t_bar_row"
NEGATIVE_CLASS  = "no_pose"
HARD_NEGATIVES  = ["lat_pulldown", "bench_press"]


TIMESTEPS = 20
FEATURES  = 103

os.makedirs(DATASET_DIR, exist_ok=True)

# =========================
# LOAD CSV → WINDOW + VIDEO_ID
# =========================
def load_csv(csv_path, label):
    X, y, vids = [], [], []

    if not os.path.exists(csv_path):
        print(f"⚠️  File not found: {csv_path}")
        return X, y, vids

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"⚠️  CSV kosong: {csv_path}")
        return X, y, vids

    # ⬅️ SIMPAN VIDEO_ID
    if "video_id" not in df.columns:
        raise RuntimeError(f"❌ video_id tidak ditemukan di {csv_path}")

    video_ids = df["video_id"].values

    df = df.drop(columns=["label", "video", "video_id"], errors="ignore")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()

    valid = 0

    for i, row in df.iterrows():
        flat = row.values.astype(np.float32)

        if flat.shape[0] != TIMESTEPS * FEATURES:
            continue

        X.append(flat.reshape(TIMESTEPS, FEATURES))
        y.append(label)
        vids.append(video_ids[i])   # ⬅️ SIMPAN VIDEO ID
        valid += 1

    print(f"  ✔ Loaded {valid} windows from {os.path.basename(csv_path)}")
    return X, y, vids

# =========================
# BUILD DATASET
# =========================
X, y, video_ids = [], [], []

print("\n📦 POSITIVE")
px, py, pv = load_csv(f"{PROCESSED_DIR}/{TARGET_EXERCISE}.csv", 1)

print("\n📦 NEGATIVE")
nx, ny, nv = load_csv(f"{PROCESSED_DIR}/{NEGATIVE_CLASS}.csv", 0)

X += px + nx
y += py + ny
video_ids += pv + nv

print("\n📦 HARD NEGATIVES")
for h in HARD_NEGATIVES:
    hx, hy, hv = load_csv(f"{PROCESSED_DIR}/{h}.csv", 0)
    X += hx
    y += hy
    video_ids += hv

# =========================
# FINALIZE
# =========================
if len(X) == 0:
    raise RuntimeError("❌ DATASET KOSONG")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
video_ids = np.array(video_ids)

X, y, video_ids = shuffle(X, y, video_ids, random_state=42)

np.save(os.path.join(DATASET_DIR, "X.npy"), X)
np.save(os.path.join(DATASET_DIR, "y.npy"), y)
np.save(os.path.join(DATASET_DIR, "video_id.npy"), video_ids)

print("\n✅ BUILD DATASET SELESAI (VIDEO-SAFE)")
print("X:", X.shape)
print("y:", y.shape)
print("video_id:", video_ids.shape)
print("Class balance:", dict(zip(*np.unique(y, return_counts=True))))
print("Unique videos:", len(np.unique(video_ids)))
