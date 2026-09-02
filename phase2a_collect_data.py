# phase2a_collect_data.py
# Records EAR and MAR values from webcam to a CSV file
# Run TWICE — once for alert, once for drowsy
# Usage:
#   python phase2a_collect_data.py --label 0 --output data/alert.csv
#   python phase2a_collect_data.py --label 1 --output data/drowsy.csv

import cv2
import dlib
import numpy as np
import csv
import argparse
import os
import time
from scipy.spatial import distance as dist

# ── Landmark indices ──────────────────────────────────────────
RIGHT_EYE_START, RIGHT_EYE_END = 36, 42
LEFT_EYE_START,  LEFT_EYE_END  = 42, 48
MOUTH_START,     MOUTH_END      = 48, 68

# ── Your personal thresholds (for visual feedback only) ───────
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60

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
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",  type=int, required=True,
                        help="0 = alert, 1 = drowsy")
    parser.add_argument("--output", type=str, required=True,
                        help="Output CSV path e.g. data/alert.csv")
    parser.add_argument("--duration", type=int, default=300,
                        help="Recording duration in seconds (default 300 = 5 min)")
    args = parser.parse_args()

    # Create data folder if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    label_name = "ALERT" if args.label == 0 else "DROWSY"
    print("=" * 55)
    print(f"  Recording: {label_name} data")
    print(f"  Output:    {args.output}")
    print(f"  Duration:  {args.duration} seconds")
    print("=" * 55)

    # Load dlib
    MODEL = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(MODEL):
        print("ERROR: shape_predictor_68_face_landmarks.dat not found!")
        return

    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(MODEL)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    # ── Countdown before recording starts ────────────────────
    print("\nGet ready! Recording starts in 5 seconds...")
    print("Press 'q' at any time to stop early.\n")

    for i in range(5, 0, -1):
        ret, frame = cap.read()
        if ret:
            img_h, img_w = frame.shape[:2]
            cv2.putText(frame, f"Starting in {i}...", (img_w//2 - 150, img_h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.putText(frame, f"Act {label_name}", (img_w//2 - 100, img_h//2 + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 255, 0) if args.label == 0 else (0, 0, 255), 2)
            cv2.imshow("Phase 2 - Data Collection", frame)
            cv2.waitKey(1000)

    # ── Open CSV and start recording ─────────────────────────
    csv_file = open(args.output, "w", newline="")
    writer   = csv.writer(csv_file)
    writer.writerow(["ear", "mar", "label"])   # header row

    start_time    = time.time()
    frame_count   = 0
    saved_count   = 0
    skipped_count = 0

    print("Recording started!")

    while True:
        elapsed = time.time() - start_time

        # Stop after duration
        if elapsed >= args.duration:
            print(f"\nTime's up! {args.duration} seconds reached.")
            break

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
            mouth_pts = get_points(shape, MOUTH_START,     MOUTH_END)

            left_ear  = compute_EAR(left_pts)
            right_ear = compute_EAR(right_pts)
            avg_ear   = (left_ear + right_ear) / 2.0
            mar       = compute_MAR(mouth_pts)

            # Save to CSV
            writer.writerow([round(avg_ear, 6), round(mar, 6), args.label])
            saved_count += 1

            # Draw feedback
            draw_dots(frame, left_pts,  (0, 255, 255))
            draw_dots(frame, right_pts, (0, 255, 255))
            draw_dots(frame, mouth_pts, (255, 0, 255))

            ear_color = (0, 0, 255) if avg_ear < EAR_THRESHOLD else (0, 255, 0)
            mar_color = (0, 0, 255) if mar > MAR_THRESHOLD      else (0, 255, 0)

            cv2.putText(frame, f"EAR: {avg_ear:.3f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, ear_color, 2)
            cv2.putText(frame, f"MAR: {mar:.3f}", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, mar_color, 2)

            # Time remaining
            remaining = int(args.duration - elapsed)
            cv2.putText(frame, f"Time left: {remaining}s", (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Saved frame count
            cv2.putText(frame, f"Saved: {saved_count} frames", (20, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Big label reminder
            label_color = (0, 255, 0) if args.label == 0 else (0, 0, 255)
            cv2.putText(frame, f"[ {label_name} ]", (img_w - 200, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, label_color, 2)

            # Print to terminal every 30 frames
            if frame_count % 30 == 0:
                print(f"  t={elapsed:>6.1f}s | EAR={avg_ear:.4f} | "
                      f"MAR={mar:.4f} | saved={saved_count}")

        else:
            skipped_count += 1
            cv2.putText(frame, "No face — reposition yourself",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 165, 255), 2)

        cv2.imshow("Phase 2 - Data Collection", frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nStopped early by user.")
            break

    # ── Cleanup ───────────────────────────────────────────────
    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 55)
    print(f"  DONE!")
    print(f"  Saved {saved_count} frames to {args.output}")
    print(f"  Skipped {skipped_count} frames (no face detected)")
    print("=" * 55)


if __name__ == "__main__":
    main()