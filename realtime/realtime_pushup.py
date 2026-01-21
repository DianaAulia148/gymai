import cv2
import json
import joblib
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque

# =========================
# CONFIG
# =========================
MODEL_DIR = "models/push-up"

TIMESTEPS = 20
FEATURES = 103
SMOOTH_WINDOW = 5

DOWN_THRESHOLD = 0.62
UP_THRESHOLD   = 0.78
MIN_DOWN_FRAMES = 2

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(f"{MODEL_DIR}/model_pushup.keras")
scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")

with open(f"{MODEL_DIR}/meta.json") as f:
    meta = json.load(f)

THRESHOLD = float(meta["threshold"])

# =========================
# MEDIAPIPE
# =========================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# =========================
# UTIL
# =========================
def calculate_angle(a, b, c):
    a, b, c = np.array([a.x,a.y,a.z]), np.array([b.x,b.y,b.z]), np.array([c.x,c.y,c.z])
    ba, bc = a-b, c-b
    cos = np.dot(ba,bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))) / 180.0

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

def extract_features(landmarks):
    feat = normalize_landmarks(landmarks)
    feat += [
        calculate_angle(landmarks[11],landmarks[13],landmarks[15]),
        calculate_angle(landmarks[12],landmarks[14],landmarks[16]),
        calculate_angle(landmarks[23],landmarks[25],landmarks[27]),
        calculate_angle(landmarks[24],landmarks[26],landmarks[28])
    ]
    return np.array(feat,dtype=np.float32)

# =========================
# BUFFERS
# =========================
sequence_buffer   = deque(maxlen=TIMESTEPS)
prediction_buffer = deque(maxlen=SMOOTH_WINDOW)

# =========================
# STATE
# =========================
reps = 0
stage = "UP"
down_frames = 0
valid_motion = False

feedback = "Tekan START untuk mulai"
is_running = False
finished = False
goal_reps = 10

# =========================
# GUI
# =========================
cv2.namedWindow("AI Push-Up Trainer")

def set_goal(val):
    global goal_reps
    goal_reps = max(1, val)

cv2.createTrackbar("REPS GOAL", "AI Push-Up Trainer", 10, 50, set_goal)

def draw_button(img, text, x, y, w, h, active=False):
    color = (0,200,0) if active else (120,120,120)
    cv2.rectangle(img,(x,y),(x+w,y+h),color,-1)
    cv2.putText(img,text,(x+18,y+30),
        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,0),2)

def mouse_event(event, x, y, flags, param):
    global is_running, reps, finished, feedback, stage, down_frames
    if event == cv2.EVENT_LBUTTONDOWN:

        if 20 < x < 140 and 150 < y < 190:
            if not finished:
                is_running = not is_running
                feedback = "Mulai push-up!" if is_running else "Pause"

        if 160 < x < 280 and 150 < y < 190:
            is_running = False
            finished = False
            reps = 0
            stage = "UP"
            down_frames = 0
            feedback = "Reset. Tekan START"

cv2.setMouseCallback("AI Push-Up Trainer", mouse_event)

# =========================
# REALTIME
# =========================
cap = cv2.VideoCapture(0)

with mp_pose.Pose(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        label = "NO POSE"
        color = (0,0,255)
        conf = 0.0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            elbow = (
                calculate_angle(lm[11], lm[13], lm[15]) +
                calculate_angle(lm[12], lm[14], lm[16])
            ) / 2

            hip = calculate_angle(lm[11], lm[23], lm[25])

            # =========================
            # REP ENGINE (MODEL + BIOMEKANIK)
            # =========================
            if is_running and not finished and valid_motion:

                if elbow < DOWN_THRESHOLD:
                    down_frames += 1
                else:
                    down_frames = 0

                if down_frames >= MIN_DOWN_FRAMES:
                    stage = "DOWN"

                if elbow > UP_THRESHOLD and stage == "DOWN":
                    reps += 1
                    stage = "UP"
                    down_frames = 0

                    if reps >= goal_reps:
                        finished = True
                        is_running = False
                        feedback = "🎉 Target tercapai!"

            # =========================
            # FEEDBACK
            # =========================
            if not valid_motion:
                feedback = "Gerakan bukan push-up"
            elif elbow > 0.82:
                feedback = "Turun lebih dalam"
            elif elbow < 0.42:
                feedback = "Dorong naik dengan stabil"
            elif hip < 0.75:
                feedback = "Pinggul terlalu turun"
            elif hip > 1.05:
                feedback = "Pinggul terlalu naik"
            else:
                feedback = "Postur bagus!"

            feat = extract_features(lm)
            if feat.shape[0] == FEATURES:
                sequence_buffer.append(feat)

        # =========================
        # MODEL PREDICT
        # =========================
        if len(sequence_buffer) == TIMESTEPS:
            X = np.array(sequence_buffer).reshape(1,TIMESTEPS,FEATURES)
            X = scaler.transform(X.reshape(-1,FEATURES)).reshape(1,TIMESTEPS,FEATURES)

            prob = float(model.predict(X, verbose=0)[0][0])
            prediction_buffer.append(prob)
            smooth = np.mean(prediction_buffer)

            if smooth >= THRESHOLD:
                label = "PUSH-UP"
                color = (0,255,0)
                conf = smooth
                valid_motion = True
            else:
                label = "NOT PUSH-UP"
                conf = smooth
                valid_motion = False
                stage = "UP"
                down_frames = 0

        # =========================
        # DISPLAY
        # =========================
        cv2.rectangle(frame,(0,0),(450,140),(0,0,0),-1)

        cv2.putText(frame,label,(10,30),
            cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2)

        cv2.putText(frame,f"Conf: {conf:.2f}",(10,60),
            cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.putText(frame,f"REPS: {reps}/{goal_reps}",(250,30),
            cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,255),2)

        cv2.putText(frame,f"Feedback: {feedback}",(10,110),
            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

        draw_button(frame,"START",20,150,120,40,is_running)
        draw_button(frame,"STOP",160,150,120,40)

        cv2.imshow("AI Push-Up Trainer", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
