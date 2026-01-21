# =====================================================
# REALTIME T-BAR ROW — STABLE AUTO REPS (FINAL FIX)
# =====================================================

import cv2, json, joblib
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque

# =========================
# CONFIG
# =========================
MODEL_DIR = "models/t bar row"

TIMESTEPS = 20
FEATURES  = 103

SMOOTH_WINDOW = 5
ANGLE_SMOOTH  = 5

PULL_DELTA_ELBOW    = 0.05   # lebih sensitif
PULL_DELTA_SHOULDER = 0.02   # bahu cuma pendukung
RETURN_RATIO = 0.6          # boleh tidak full extend
COOLDOWN_FRAMES = 6   
VALID_MIN_CONF = 0.6
# lebih responsif
       # anti double count

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(
    f"{MODEL_DIR}/model_t_bar_row.keras",
    compile=False
)
scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")

with open(f"{MODEL_DIR}/meta.json") as f:
    THRESHOLD = float(json.load(f)["threshold"])

# =========================
# MEDIAPIPE
# =========================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# =========================
# UTIL FUNCTIONS
# =========================
def angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))) / 180.0

def shoulder_dist(lm):
    l = np.linalg.norm([lm[11].x - lm[23].x, lm[11].y - lm[23].y])
    r = np.linalg.norm([lm[12].x - lm[24].x, lm[12].y - lm[24].y])
    return (l + r) / 2

def normalize(lm):
    center = np.mean([
        [lm[23].x, lm[23].y, lm[23].z],
        [lm[24].x, lm[24].y, lm[24].z]
    ], axis=0)
    out = []
    for p in lm:
        out.extend([p.x - center[0], p.y - center[1], p.z - center[2]])
    return out

def extract(lm):
    feat = normalize(lm)
    feat += [
        angle(lm[11], lm[13], lm[15]),
        angle(lm[12], lm[14], lm[16]),
        angle(lm[23], lm[25], lm[27]),
        angle(lm[24], lm[26], lm[28]),
    ]
    return np.array(feat, dtype=np.float32)

# =========================
# BUFFERS
# =========================
seq_buf   = deque(maxlen=TIMESTEPS)
pred_buf  = deque(maxlen=SMOOTH_WINDOW)
angle_buf = deque(maxlen=ANGLE_SMOOTH)

# =========================
# STATE
# =========================
state = "EXTENDED"
reps = 0
cooldown = 0

is_running = False
calibrated = False

elbow_ref = None
shoulder_ref = None

# =========================
# GUI
# =========================
def draw_btn(img, t, x, y, w, h, on=False):
    cv2.rectangle(img, (x, y), (x+w, y+h),
                  (0, 200, 0) if on else (130, 130, 130), -1)
    cv2.putText(img, t, (x+20, y+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

def mouse(event, x, y, _, __):
    global is_running, reps, state, calibrated
    if event == cv2.EVENT_LBUTTONDOWN:
        if 20 < x < 140 and 190 < y < 230:      # START
            is_running = not is_running
            reps = 0
            state = "EXTENDED"
            calibrated = False
            seq_buf.clear()
            pred_buf.clear()
            angle_buf.clear()
        elif 160 < x < 280 and 190 < y < 230:   # RESET
            is_running = False
            reps = 0
            state = "EXTENDED"
            calibrated = False
            seq_buf.clear()
            pred_buf.clear()
            angle_buf.clear()

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)
cv2.namedWindow("AI T-Bar Row Trainer")
cv2.setMouseCallback("AI T-Bar Row Trainer", mouse)

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        elbow_s = None
        shoulder_s = None
        valid = False
        conf = 0.0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            elbow = (
                angle(lm[11], lm[13], lm[15]) +
                angle(lm[12], lm[14], lm[16])
            ) / 2
            shoulder = shoulder_dist(lm)

            angle_buf.append((elbow, shoulder))
            elbow_s = np.mean([a[0] for a in angle_buf])
            shoulder_s = np.mean([a[1] for a in angle_buf])

            feat = extract(lm)
            if feat.shape[0] == FEATURES:
                seq_buf.append(feat)

        # ===== MODEL VALIDATION =====
        if len(seq_buf) == TIMESTEPS:
            X = np.array(seq_buf).reshape(1, TIMESTEPS, FEATURES)
            X = scaler.transform(X.reshape(-1, FEATURES)).reshape(1, TIMESTEPS, FEATURES)
            p = model.predict(X, verbose=0)[0][0]
            pred_buf.append(p)
            conf = float(np.mean(pred_buf))
            valid = conf >= THRESHOLD

        # ===== CALIBRATION (ONLY EXTENDED) =====
        if is_running and not calibrated and elbow_s is not None:
            if len(angle_buf) == ANGLE_SMOOTH:
                elbow_ref = elbow_s
                shoulder_ref = shoulder_s
                calibrated = True

        # ===== FSM REPS (HUMAN FRIENDLY) =====
        if is_running and calibrated and elbow_s is not None and conf >= VALID_MIN_CONF:

            if cooldown > 0:
                cooldown -= +1

            # PULL PHASE
            if state == "EXTENDED":
                if elbow_s < elbow_ref - PULL_DELTA_ELBOW:
                    state = "PULLED"

            # RETURN PHASE (COUNT REP)
            elif state == "PULLED" and cooldown == 0:
                if elbow_s >= elbow_ref - (PULL_DELTA_ELBOW * RETURN_RATIO):
                    reps += 1
                    state = "EXTENDED"
                    cooldown = COOLDOWN_FRAMES


        # ===== DISPLAY =====
        cv2.rectangle(frame, (0, 0), (540, 220), (0, 0, 0), -1)

        cv2.putText(frame, "BENAR T BAR ROW" if valid else "SALAH T BAR ROW",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0) if valid else (0, 0, 255), 2)

        cv2.putText(frame, f"STATE: {state}",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)

        cv2.putText(frame, f"REPS: {reps}",
                    (360, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                    (0, 255, 255), 3)

        cv2.putText(frame,
                    "CALIBRATED" if calibrated else "CALIBRATING...",
                    (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if calibrated else (0, 255, 255), 2)

        draw_btn(frame, "START", 20, 190, 120, 40, is_running)
        draw_btn(frame, "RESET", 160, 190, 120, 40)

        cv2.imshow("AI T-Bar Row Trainer", frame)
        if cv2.waitKey(1) == 27:
            break

cap.release()
cv2.destroyAllWindows()
