import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['GLOG_minloglevel'] = '3'

import cv2
import dlib
import numpy as np
import time
import threading
from collections import deque
from scipy.spatial import distance as dist

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────
WINDOW_SIZE      = 30
DROWSY_THRESHOLD = 0.5
ALARM_DURATION   = 2.0

YOUR_BASELINE_EAR = 0.28
YOUR_BASELINE_MAR = 0.35

# ─────────────────────────────────────────────────────────────
# Landmark indices
# ─────────────────────────────────────────────────────────────
RIGHT_EYE_START, RIGHT_EYE_END = 36, 42
LEFT_EYE_START,  LEFT_EYE_END  = 42, 48
MOUTH_START,     MOUTH_END      = 48, 68

# ─────────────────────────────────────────────────────────────
# Math functions
# ─────────────────────────────────────────────────────────────
def get_points(shape, start, end):
    pts = []
    for i in range(start, end):
        pts.append([shape.part(i).x, shape.part(i).y])
    return np.array(pts, dtype=np.float64)

def compute_EAR(eye_pts):
    A = dist.euclidean(eye_pts[1], eye_pts[5])
    B = dist.euclidean(eye_pts[2], eye_pts[4])
    C = dist.euclidean(eye_pts[0], eye_pts[3])
    return (A + B) / (2.0 * C)

def compute_MAR(mouth_pts):
    A = dist.euclidean(mouth_pts[2],  mouth_pts[10])
    B = dist.euclidean(mouth_pts[4],  mouth_pts[8])
    C = dist.euclidean(mouth_pts[0],  mouth_pts[6])
    return (A + B) / (2.0 * C)

def draw_dots(frame, pts, color):
    for (x, y) in pts.astype(int):
        cv2.circle(frame, (x, y), 2, color, -1)

# ─────────────────────────────────────────────────────────────
# Alarm
# ─────────────────────────────────────────────────────────────
alarm_playing = False

def play_alarm():
    global alarm_playing
    alarm_playing = True
    try:
        import winsound
        winsound.Beep(1000, int(ALARM_DURATION * 1000))
    except ImportError:
        print("\a\a\a")
    alarm_playing = False

def trigger_alarm():
    global alarm_playing
    if not alarm_playing:
        threading.Thread(target=play_alarm, daemon=True).start()

# ─────────────────────────────────────────────────────────────
# Calibration — runs for 3 seconds at startup
# Measures THIS person's natural resting EAR and MAR
# ─────────────────────────────────────────────────────────────
def run_calibration(cap, detector, predictor):
    print("=" * 55)
    print("  CALIBRATION")
    print("  Keep eyes open, look straight at camera")
    print("  Calibrating for 3 seconds...")
    print("=" * 55)

    calib_ears = []
    calib_mars = []
    start = time.time()

    while time.time() - start < 3.0:
        ret, frame = cap.read()
        if not ret:
            break

        img_h, img_w = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 1)

        remaining = int(3 - (time.time() - start)) + 1

        if len(faces) > 0:
            shape     = predictor(gray, faces[0])
            left_pts  = get_points(shape, LEFT_EYE_START,  LEFT_EYE_END)
            right_pts = get_points(shape, RIGHT_EYE_START, RIGHT_EYE_END)
            mouth_pts = get_points(shape, MOUTH_START,      MOUTH_END)

            left_ear  = compute_EAR(left_pts)
            right_ear = compute_EAR(right_pts)
            avg_ear   = (left_ear + right_ear) / 2.0
            mar       = compute_MAR(mouth_pts)

            calib_ears.append(avg_ear)
            calib_mars.append(mar)

            # Draw dots during calibration
            draw_dots(frame, left_pts,  (0, 255, 255))
            draw_dots(frame, right_pts, (0, 255, 255))
            draw_dots(frame, mouth_pts, (255, 0, 255))

            cv2.putText(frame, f"EAR: {avg_ear:.3f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Calibration UI
        cv2.rectangle(frame, (0, 0), (img_w, 100), (30, 30, 30), -1)
        cv2.putText(frame, "CALIBRATING — Keep eyes open!",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Starting in {remaining}s...",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

        # Progress bar
        elapsed_pct = min((time.time() - start) / 3.0, 1.0)
        bar_w = int(img_w * elapsed_pct)
        cv2.rectangle(frame, (0, img_h - 15),
                      (bar_w, img_h), (0, 255, 0), -1)

        cv2.imshow("Phase 4 — Drowsiness Detector", frame)
        cv2.waitKey(1)

    # Calculate baseline
    if len(calib_ears) >= 10:
        baseline_ear = float(np.mean(calib_ears))
        baseline_mar = float(np.mean(calib_mars))
        print(f"\n  Calibration successful!")
        print(f"  This person's baseline EAR: {baseline_ear:.4f}")
        print(f"  This person's baseline MAR: {baseline_mar:.4f}")
        print(f"  Your training baseline EAR: {YOUR_BASELINE_EAR:.4f}")
        print(f"  Scaling factor:             {YOUR_BASELINE_EAR/baseline_ear:.4f}")
        return baseline_ear, baseline_mar
    else:
        print("\n  Calibration failed — not enough frames.")
        print(f"  Using default baseline EAR: {YOUR_BASELINE_EAR}")
        return YOUR_BASELINE_EAR, YOUR_BASELINE_MAR

# ─────────────────────────────────────────────────────────────
# HUD
# ─────────────────────────────────────────────────────────────
def draw_hud(frame, avg_ear, mar, prediction, buffer_size,
             img_w, img_h, baseline_ear):

    is_drowsy = prediction > DROWSY_THRESHOLD

    # Dark top panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (img_w, 165), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # EAR
    ear_color = (0, 0, 255) if avg_ear < (baseline_ear * 0.75) else (0, 255, 0)
    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, ear_color, 2)

    # MAR
    mar_color = (0, 0, 255) if mar > 0.60 else (0, 255, 0)
    cv2.putText(frame, f"MAR: {mar:.3f}", (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, mar_color, 2)

    # Baseline info
    cv2.putText(frame, f"Baseline EAR: {baseline_ear:.3f}", (20, 101),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    # Buffer
    buf_color = (0, 255, 255) if buffer_size < WINDOW_SIZE else (255, 255, 255)
    cv2.putText(frame, f"Buffer: {buffer_size}/{WINDOW_SIZE}",
                (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, buf_color, 2)

    # Drowsiness bar
    bar_x, bar_y, bar_w, bar_h = 20, 143, 200, 16
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    fill_color = (0, 0, 255) if is_drowsy else (0, 200, 0)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + int(bar_w * prediction), bar_y + bar_h),
                  fill_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    cv2.putText(frame, f"Drowsy: {int(prediction*100)}%",
                (bar_x + bar_w + 10, bar_y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Bottom status banner
    if buffer_size < WINDOW_SIZE:
        cv2.putText(frame, f"Warming up... ({buffer_size}/{WINDOW_SIZE})",
                    (img_w // 2 - 180, img_h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    elif is_drowsy:
        cv2.rectangle(frame, (0, img_h - 80),
                      (img_w, img_h), (0, 0, 180), -1)
        cv2.putText(frame, "!! DROWSY ALERT — WAKE UP !!",
                    (img_w // 2 - 260, img_h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    else:
        cv2.rectangle(frame, (0, img_h - 60),
                      (img_w, img_h), (0, 120, 0), -1)
        cv2.putText(frame, "ALERT — Stay Safe",
                    (img_w // 2 - 140, img_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    # Check files
    for f in ["drowsiness_model.h5",
              "shape_predictor_68_face_landmarks.dat"]:
        if not os.path.exists(f):
            print(f"ERROR: {f} not found!")
            return

    # Load model
    print("Loading LSTM model...")
    model = load_model("drowsiness_model.h5")
    print(f"  Input shape: {model.input_shape}")

    # Load dlib
    print("Loading dlib detectors...")
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(
                    "shape_predictor_68_face_landmarks.dat")
    print("All models loaded!\n")

    # Open webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    try:
        # ── Calibration ───────────────────────────────────────
        baseline_ear, baseline_mar = run_calibration(
            cap, detector, predictor)

        print("\n" + "=" * 55)
        print("  Phase 4 — Live Drowsiness Detection")
        print("  Press 'q' to quit")
        print("=" * 55)
        print("Warming up — need 30 frames before predictions...\n")

        buffer       = deque(maxlen=WINDOW_SIZE)
        prediction   = 0.0
        frame_count  = 0
        drowsy_count = 0
        alert_count  = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            img_h, img_w = frame.shape[:2]
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector(gray, 1)

            if len(faces) > 0:
                shape = predictor(gray, faces[0])

                left_pts  = get_points(shape, LEFT_EYE_START,  LEFT_EYE_END)
                right_pts = get_points(shape, RIGHT_EYE_START, RIGHT_EYE_END)
                mouth_pts = get_points(shape, MOUTH_START,      MOUTH_END)

                left_ear  = compute_EAR(left_pts)
                right_ear = compute_EAR(right_pts)
                avg_ear   = (left_ear + right_ear) / 2.0
                mar       = compute_MAR(mouth_pts)

                # ── Normalize to YOUR training baseline ───────
                # This is the key fix for different faces
                # Everyone's values get scaled to match what
                # the model was trained on
                norm_ear = avg_ear / baseline_ear * YOUR_BASELINE_EAR
                norm_mar = mar     / baseline_mar * YOUR_BASELINE_MAR

                # Add normalized values to buffer
                buffer.append([norm_ear, norm_mar])

                if len(buffer) == WINDOW_SIZE:
                    seq        = np.array(buffer,
                                          dtype=np.float32)
                    seq        = seq.reshape(1, WINDOW_SIZE, 2)
                    prediction = float(
                        model.predict(seq, verbose=0)[0][0])

                    if prediction > DROWSY_THRESHOLD:
                        drowsy_count += 1
                        trigger_alarm()
                        if frame_count % 15 == 0:
                            print(f"  DROWSY — "
                                  f"{prediction:.2%} confidence")
                    else:
                        alert_count += 1
                        if frame_count % 30 == 0:
                            print(f"  Alert  — "
                                  f"{1-prediction:.2%} confidence")

                draw_dots(frame, left_pts,  (0, 255, 255))
                draw_dots(frame, right_pts, (0, 255, 255))
                draw_dots(frame, mouth_pts, (255, 0, 255))

                cv2.rectangle(frame,
                    (faces[0].left(),  faces[0].top()),
                    (faces[0].right(), faces[0].bottom()),
                    (100, 100, 100), 1)

                draw_hud(frame, avg_ear, mar, prediction,
                         len(buffer), img_w, img_h, baseline_ear)

            else:
                cv2.putText(frame,
                    "No face detected — reposition",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 165, 255), 2)

            cv2.imshow("Phase 4 — Drowsiness Detector", frame)
            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        time.sleep(0.5)
        print("Camera released.")

    total = drowsy_count + alert_count
    if total > 0:
        print(f"\n{'='*55}")
        print(f"  Session Summary")
        print(f"  Alert:  {alert_count} ({alert_count/total*100:.1f}%)")
        print(f"  Drowsy: {drowsy_count} ({drowsy_count/total*100:.1f}%)")
        print(f"{'='*55}")

if __name__ == "__main__":
    main()