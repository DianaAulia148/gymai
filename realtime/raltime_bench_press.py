import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import joblib

# Fungsi hitung sudut
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

# Load model & label encoder
model = load_model("models/Shoulder Press/model_Shoulder_Press.keras")
le = joblib.load("models/Shoulder Press/scaler.pkl")

# Inisialisasi MediaPipe dan kamera
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=0, min_detection_confidence=0.5)
cap = cv2.VideoCapture(0)

# Variabel penghitung
counter = 0
status = "start"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        landmarks = result.pose_landmarks.landmark
        pose_data = [coord for lm in landmarks for coord in [lm.x, lm.y, lm.z]]
        input_data = np.array(pose_data).reshape(1, 1, -1)

        # Prediksi label
        prediction = model.predict(input_data, verbose=0)
        label = le.inverse_transform([np.argmax(prediction)])[0]

        # Titik kanan: shoulder - elbow - wrist
        shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
        wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

        angle_elbow = calculate_angle(shoulder, elbow, wrist)

        # === Feedback Bench Press ===
        if angle_elbow > 160:
            status_text = "Dorong ke atas (press)"
            color = (0, 255, 0)
        elif angle_elbow < 90:
            status_text = "Turunkan ke dada"
            color = (0, 255, 0)
        else:
            status_text = "Gerakan setengah!"
            color = (0, 0, 255)

        # === Counter ===
        if angle_elbow < 90 and status == "start":
            status = "down"
        elif angle_elbow > 160 and status == "down":
            counter += 1
            status = "start"

        # === Tampilan Informasi ===
        cv2.putText(frame, f"Prediksi: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Sudut siku: {int(angle_elbow)}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, status_text, (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Count: {counter}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # === Gambar Landmark ===
        mp.solutions.drawing_utils.draw_landmarks(
            frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=color, thickness=2, circle_radius=4),
            connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(200, 200, 200), thickness=2)
        )

    cv2.imshow("Bench Press Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
