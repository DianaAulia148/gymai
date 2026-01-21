# =====================================================
# REALTIME SHOULDER PRESS — SIMPLIFIED DEBUG VERSION
# =====================================================

import cv2, json, joblib
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque
import warnings

# =========================
# CONFIG - SIMPLIFIED
# =========================
MODEL_DIR = "models/Shoulder Press"

TIMESTEPS = 20
FEATURES = 103

# Load model dengan multiple fallback options
try:
    # Coba beberapa nama file model yang mungkin
    model_paths = [
        f"{MODEL_DIR}/model_pushup.keras",
        f"{MODEL_DIR}/model_Shoulder_Press.keras",
        f"{MODEL_DIR}/model.keras"
    ]
    
    model = None
    model_path = None
    
    for path in model_paths:
        try:
            model = tf.keras.models.load_model(path, compile=False)
            model_path = path
            print(f"✅ Model loaded from: {path}")
            break
        except:
            continue
    
    if model is None:
        raise FileNotFoundError("No model file found")
    
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    
    with open(f"{MODEL_DIR}/meta.json") as f:
        meta = json.load(f)
        THRESHOLD = float(meta["threshold"])
    
    print(f"   Threshold: {THRESHOLD:.4f}")
    print(f"   Timesteps: {TIMESTEPS}, Features: {FEATURES}")
    
except Exception as e:
    print(f"❌ Error loading: {e}")
    print("Checking files in model directory:")
    import os
    if os.path.exists(MODEL_DIR):
        for f in os.listdir(MODEL_DIR):
            print(f"  - {f}")
    exit()

# =========================
# MEDIAPIPE
# =========================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
warnings.filterwarnings("ignore")

# =========================
# SIMPLE ANGLE CALCULATION
# =========================
def calculate_angle(a, b, c):
    """Simple angle calculation - 2D saja"""
    try:
        a = np.array([a.x, a.y])
        b = np.array([b.x, b.y])
        c = np.array([c.x, c.y])
        
        ba = a - b
        bc = c - b
        
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        cosine = np.clip(cosine, -1, 1)
        
        return np.degrees(np.arccos(cosine))
    except:
        return 90.0

def normalize_landmarks(lm):
    """Simple normalization - sama dengan training"""
    try:
        # Hip center
        hip_x = (lm[23].x + lm[24].x) / 2
        hip_y = (lm[23].y + lm[24].y) / 2
        hip_z = (lm[23].z + lm[24].z) / 2
        
        features = []
        for point in lm:
            features.extend([point.x - hip_x, point.y - hip_y, point.z - hip_z])
        
        return features
    except:
        return [0.0] * 99

def extract_features_simple(lm):
    """Simple feature extraction - fokus pada fungsi dasar"""
    features = normalize_landmarks(lm)
    
    # Basic angles (4 saja seperti di training)
    angles = [
        calculate_angle(lm[11], lm[13], lm[15]) / 180.0,
        calculate_angle(lm[12], lm[14], lm[16]) / 180.0,
        calculate_angle(lm[11], lm[23], lm[25]) / 180.0,  # Hip angle
        calculate_angle(lm[12], lm[24], lm[26]) / 180.0,  # Hip angle
    ]
    
    features.extend(angles)
    
    # Pad to 103 features
    if len(features) < FEATURES:
        features.extend([0.0] * (FEATURES - len(features)))
    
    return np.array(features, dtype=np.float32)

# =========================
# SIMPLE BUFFERS
# =========================
seq_buffer = deque(maxlen=TIMESTEPS)
pred_buffer = deque(maxlen=5)
angle_buffer = deque(maxlen=5)

# =========================
# SIMPLE STATE
# =========================
state = "DOWN"
reps = 0
is_running = False
is_calibrated = False
start_angle = None
elbow_up_threshold = None
confidence = 0.0

# =========================
# GUI
# =========================
def draw_simple_button(img, text, x, y, w, h, active=False):
    color = (0, 200, 0) if active else (100, 100, 100)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    text_x = x + (w - text_size[0]) // 2
    text_y = y + (h + text_size[1]) // 2
    
    cv2.putText(img, text, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

# =========================
# MAIN - SIMPLIFIED
# =========================
def main():
    global state, reps, is_running, is_calibrated, start_angle, elbow_up_threshold, confidence
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera error")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    cv2.namedWindow("Shoulder Press - DEBUG")
    
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:
        
        frame_count = 0
        debug_info = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            
            elbow_angle = None
            prediction_valid = False
            current_confidence = 0.0
            
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                
                # Simple drawing
                mp_draw.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
                )
                
                # Calculate elbow angle
                left_elbow = calculate_angle(lm[11], lm[13], lm[15])
                right_elbow = calculate_angle(lm[12], lm[14], lm[16])
                elbow_angle = (left_elbow + right_elbow) / 2
                
                angle_buffer.append(elbow_angle)
                smoothed_angle = np.mean(angle_buffer) if angle_buffer else elbow_angle
                
                # Extract features
                features = extract_features_simple(lm)
                
                if len(features) == FEATURES:
                    seq_buffer.append(features)
                
                # Model prediction (only when buffer full)
                if len(seq_buffer) == TIMESTEPS:
                    try:
                        X = np.array(seq_buffer).reshape(1, TIMESTEPS, FEATURES)
                        X_flat = X.reshape(-1, FEATURES)
                        X_scaled = scaler.transform(X_flat).reshape(1, TIMESTEPS, FEATURES)
                        
                        pred = model.predict(X_scaled, verbose=0)[0][0]
                        pred_buffer.append(pred)
                        
                        current_confidence = float(np.mean(pred_buffer))
                        confidence = current_confidence
                        prediction_valid = current_confidence >= THRESHOLD
                        
                    except Exception as e:
                        print(f"Prediction error: {e}")
                
                # === SIMPLE CALIBRATION ===
                if is_running and not is_calibrated and elbow_angle is not None:
                    if len(angle_buffer) == 5:  # Wait for buffer to fill
                        start_angle = smoothed_angle
                        elbow_up_threshold = start_angle + 50  # 50° ROM
                        is_calibrated = True
                        print(f"✅ CALIBRATED: Start={start_angle:.1f}°, Up={elbow_up_threshold:.1f}°")
                        print(f"   Current confidence: {current_confidence:.3f}")
                        print(f"   Prediction valid: {prediction_valid}")
                
                # === SIMPLE FSM ===
                if is_running and is_calibrated and elbow_angle is not None:
                    # Simple state machine - focus on model confidence first
                    if prediction_valid:
                        if state == "DOWN":
                            if elbow_angle > start_angle + 10:  # Start moving up
                                state = "UP"
                                print(f"🔼 Started press: {elbow_angle:.1f}°")
                        
                        elif state == "UP":
                            if elbow_angle >= elbow_up_threshold:
                                state = "TOP"
                                print(f"🔝 Reached top: {elbow_angle:.1f}°")
                        
                        elif state == "TOP":
                            if elbow_angle <= start_angle + 20:  # Returned enough
                                reps += 1
                                state = "DOWN"
                                print(f"✅ Rep {reps} counted!")
                    else:
                        # Model says not valid
                        if state != "DOWN":
                            state = "DOWN"
                            print("⚠️ Model says not shoulder press")
            
            # === DISPLAY - SIMPLE ===
            # Clear top area
            cv2.rectangle(frame, (0, 0), (w, 220), (0, 0, 0), -1)
            
            # Status
            if not is_running:
                status = "CLICK START"
                color = (100, 100, 255)
            elif not is_calibrated:
                status = "CALIBRATING..."
                color = (255, 255, 0)
            elif prediction_valid:
                status = "✅ SHOULDER PRESS"
                color = (0, 255, 0)
            else:
                status = "❌ NOT SHOULDER PRESS"
                color = (0, 0, 255)
            
            cv2.putText(frame, status, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            
            # Confidence
            conf_color = (0, 255, 255) if confidence >= THRESHOLD else (0, 150, 255)
            cv2.putText(frame, f"CONF: {confidence:.3f} (Threshold: {THRESHOLD:.3f})", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, conf_color, 2)
            
            # Angle info
            if elbow_angle is not None:
                cv2.putText(frame, f"ELBOW: {elbow_angle:.1f}°", (20, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
                
                if is_calibrated and start_angle is not None:
                    progress = min(100, ((elbow_angle - start_angle) / 50) * 100)
                    cv2.putText(frame, f"PROGRESS: {progress:.0f}%", (20, 160),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Reps
            cv2.putText(frame, f"REPS: {reps}", (w - 200, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
            
            # Start button
            button_text = "STOP" if is_running else "START"
            draw_simple_button(frame, button_text, 20, 180, 120, 40, is_running)
            
            # Debug info
            if frame_count % 30 == 0 and len(seq_buffer) > 0:
                debug_info = [
                    f"Buffer: {len(seq_buffer)}/{TIMESTEPS}",
                    f"Pred valid: {prediction_valid}",
                    f"State: {state}"
                ]
            
            y_pos = 230
            for info in debug_info:
                cv2.putText(frame, info, (20, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                y_pos += 20
            
            # Instructions
            cv2.putText(frame, "ESC: Exit | R: Reset | Click START button", 
                       (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            
            cv2.imshow("Shoulder Press - DEBUG", frame)
            
            # Mouse click for button
            def mouse_click(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    if 20 <= x <= 140 and 180 <= y <= 220:
                        global is_running, reps, is_calibrated, start_angle
                        is_running = not is_running
                        
                        if is_running:
                            print("\n" + "="*50)
                            print("▶️ STARTING SHOULDER PRESS TRAINER")
                            print("="*50)
                            reps = 0
                            state = "DOWN"
                            is_calibrated = False
                            start_angle = None
                            seq_buffer.clear()
                            pred_buffer.clear()
                            angle_buffer.clear()
                            print("Stand in starting position (elbows bent)")
                            print(f"Model threshold: {THRESHOLD:.3f}")
                        else:
                            print("⏸️ STOPPED")
            
            cv2.setMouseCallback("Shoulder Press - DEBUG", mouse_click)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("👋 Exiting...")
                break
            elif key == ord('r'):
                reps = 0
                print("🔄 Reps reset")
            
            frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()