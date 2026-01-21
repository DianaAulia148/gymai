import os, cv2, csv, json, hashlib
import mediapipe as mp
import numpy as np

# =========================
# CONFIG
# =========================
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

SEQUENCE_LENGTH = 20
STRIDE = 4
FRAME_SKIP = 1
MAX_FRAME_PER_VIDEO = 1200
MAX_SEQUENCE_PER_VIDEO = 25
FRAME_WARMUP = 3

NUM_LANDMARKS = 33
FEATURES_PER_FRAME = 33 * 3 + 4

os.makedirs(PROCESSED_DIR, exist_ok=True)

# =========================
# MEDIAPIPE
# =========================
mp_pose = mp.solutions.pose

# =========================
# UTIL
# =========================
def calculate_angle(a, b, c):
    a, b, c = np.array([a.x,a.y,a.z]), np.array([b.x,b.y,b.z]), np.array([c.x,c.y,c.z])
    ba, bc = a-b, c-b
    denom = np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6
    cos = np.clip(np.dot(ba,bc)/denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos)) / 180.0

def normalize_landmarks(lm):
    center = np.array([
        (lm[23].x + lm[24].x)/2,
        (lm[23].y + lm[24].y)/2,
        (lm[23].z + lm[24].z)/2
    ])
    out=[]
    for p in lm:
        out.extend([p.x-center[0], p.y-center[1], p.z-center[2]])
    return out

def video_id(label, video):
    return int(hashlib.md5(f"{label}/{video}".encode()).hexdigest()[:8],16)

# =========================
# CSV HEADER
# =========================
header=["label","video_id","video"]
for t in range(SEQUENCE_LENGTH):
    for i in range(NUM_LANDMARKS):
        header += [f"x{i}_t{t}",f"y{i}_t{t}",f"z{i}_t{t}"]
    header += [
        f"left_elbow_t{t}",
        f"right_elbow_t{t}",
        f"left_knee_t{t}",
        f"right_knee_t{t}"
    ]

# =========================
# STATS
# =========================
stats={"total_videos":0,"total_sequences":0,"labels":{}}

# =========================
# MAIN
# =========================
with mp_pose.Pose(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    for cls in sorted(os.listdir(RAW_DIR)):
        cls_path=os.path.join(RAW_DIR,cls)
        if not os.path.isdir(cls_path):
            continue

        label=cls.replace(" ","_").lower()
        out_csv=os.path.join(PROCESSED_DIR,f"{label}.csv")
        label_seq=0

        print(f"\n📂 Processing class: {label}")

        with open(out_csv,"w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(header)

            for video in sorted(os.listdir(cls_path)):
                if not video.endswith(".mp4"):
                    continue

                cap=cv2.VideoCapture(os.path.join(cls_path,video))
                if not cap.isOpened():
                    continue

                stats["total_videos"]+=1
                vid_id=video_id(label,video)

                buffer=[]
                frame_idx=0
                processed=0
                seq_count=0

                while frame_idx<MAX_FRAME_PER_VIDEO:
                    ret,frame=cap.read()
                    if not ret:
                        break
                    frame_idx+=1

                    if frame_idx<=FRAME_WARMUP:
                        continue

                    processed+=1
                    if processed%FRAME_SKIP!=0:
                        continue

                    res=pose.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                    if not res.pose_landmarks:
                        if buffer:
                            buffer.pop(0)   # ❗ tolerant
                        continue

                    lm=res.pose_landmarks.landmark
                    feat=normalize_landmarks(lm)
                    feat+= [
                        calculate_angle(lm[11],lm[13],lm[15]),
                        calculate_angle(lm[12],lm[14],lm[16]),
                        calculate_angle(lm[23],lm[25],lm[27]),
                        calculate_angle(lm[24],lm[26],lm[28])
                    ]

                    if len(feat)!=FEATURES_PER_FRAME:
                        continue

                    buffer.append(feat)

                    if len(buffer)==SEQUENCE_LENGTH:
                        if seq_count>=MAX_SEQUENCE_PER_VIDEO:
                            break

                        row=[label,vid_id,video]
                        for b in buffer:
                            row.extend(b)

                        writer.writerow(row)

                        buffer=buffer[STRIDE:]
                        seq_count+=1
                        label_seq+=1
                        stats["total_sequences"]+=1

                cap.release()
                print(f"  ▶ {video} | sequences: {seq_count}")

        stats["labels"][label]=label_seq

# =========================
# SAVE STATS
# =========================
with open(os.path.join(PROCESSED_DIR,"dataset_stats.json"),"w") as f:
    json.dump(stats,f,indent=2)

print("\n🎯 EXTRACT LANDMARKS SELESAI — STABIL & SIAP BUILD DATASET")
