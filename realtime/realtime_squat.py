# =====================================================
# REALTIME SQUAT — ABSOLUTE THRESHOLD (PASTI HITUNG)
# =====================================================

import cv2, json, joblib
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque

# =========================
# CONFIG
# =========================
MODEL_DIR = "models/Squat"

TIMESTEPS = 20
FEATURES = 103

SMOOTH_WINDOW = 5
ANGLE_SMOOTH = 5

SQUAT_DOWN_THRESHOLD = 0.72   # 🔽 masuk squat
SQUAT_UP_THRESHOLD   = 0.82   # 🔼 balik berdiri

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(
    f"{MODEL_DIR}/model_Squat.keras",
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
# UTIL
# =========================
def angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))) / 180.0

def normalize(lm):
    center = np.mean([[lm[23].x, lm[23].y],
                      [lm[24].x, lm[24].y]], axis=0)
    out = []
    for p in lm:
        out.extend([p.x - center[0], p.y - center[1], p.z])
    return out

def extract(lm):
    feat = normalize(lm)
    feat += [
        angle(lm[23], lm[25], lm[27]),
        angle(lm[24], lm[26], lm[28]),
        angle(lm[11], lm[23], lm[25]),
        angle(lm[12], lm[24], lm[26]),
    ]
    return np.array(feat, dtype=np.float32)

# =========================
# BUFFERS
# =========================
seq_buf  = deque(maxlen=TIMESTEPS)
pred_buf = deque(maxlen=SMOOTH_WINDOW)
knee_buf = deque(maxlen=ANGLE_SMOOTH)

# =========================
# STATE
# =========================
state = "STANDING"
reps = 0
is_running = False
calibrated = False

# =========================
# GUI
# =========================
def draw_btn(img, t, x, y, w, h, on=False):
    cv2.rectangle(img, (x, y), (x+w, y+h),
                  (0,200,0) if on else (130,130,130), -1)
    cv2.putText(img, t, (x+20, y+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

def mouse(event, x, y, *_):
    global is_running, reps, state, calibrated
    if event == cv2.EVENT_LBUTTONDOWN:
        is_running = not is_running
        reps = 0
        state = "STANDING"
        calibrated = False
        seq_buf.clear()
        pred_buf.clear()
        knee_buf.clear()

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)
cv2.namedWindow("AI Squat Trainer")
cv2.setMouseCallback("AI Squat Trainer", mouse)

with mp_pose.Pose(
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

        knee_s, conf, valid = None, 0.0, False

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            knee = (angle(lm[23], lm[25], lm[27]) +
                    angle(lm[24], lm[26], lm[28])) / 2

            knee_buf.append(knee)
            knee_s = np.mean(knee_buf)

            feat = extract(lm)
            if feat.shape[0] == FEATURES:
                seq_buf.append(feat)

        # =========================
        # MODEL VALIDATION
        # =========================
        if len(seq_buf) == TIMESTEPS:
            X = np.array(seq_buf)
            X = scaler.transform(X.reshape(-1, FEATURES)) \
                    .reshape(1, TIMESTEPS, FEATURES)
            conf = float(np.mean(model.predict(X, verbose=0)))
            valid = conf >= THRESHOLD

        # =========================
        # CALIBRATION
        # =========================
        if is_running and not calibrated and knee_s is not None:
            if knee_s > 0.80:
                calibrated = True

        # =========================
        # FSM — ABSOLUTE (PASTI HITUNG)
        # =========================
        if is_running and calibrated and knee_s is not None:

            if state == "STANDING":
                if knee_s < SQUAT_DOWN_THRESHOLD:
                    state = "SQUAT"

            elif state == "SQUAT":
                if knee_s > SQUAT_UP_THRESHOLD:
                    reps += 1
                    state = "STANDING"

        # =========================
        # DISPLAY
        # =========================
        cv2.rectangle(frame, (0,0), (540,220), (0,0,0), -1)

        cv2.putText(frame,
            "GERAKAN SQUAT BENAR" if valid else "BUKAN GERAKAN SQUAT",
            (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            (0,255,0) if valid else (0,0,255), 2)

        cv2.putText(frame, f"STATE: {state}",
            (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.putText(frame, f"CONF: {conf:.2f}",
            (10,110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        cv2.putText(frame,
            f"KNEE: {knee_s:.3f}" if knee_s else "KNEE: ---",
            (10,140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        cv2.putText(frame, f"REPS: {reps}",
            (360,90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0,255,255), 3)

        draw_btn(frame, "START / RESET", 20, 190, 260, 40, is_running)

        cv2.imshow("AI Squat Trainer", frame)
        if cv2.waitKey(1) == 27:
            break

cap.release()
cv2.destroyAllWindows()
