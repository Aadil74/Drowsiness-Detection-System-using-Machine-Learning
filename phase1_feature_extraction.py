import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist

# Landmark index ranges for dlib 68-point model
RIGHT_EYE_START, RIGHT_EYE_END = 36, 42
LEFT_EYE_START,  LEFT_EYE_END  = 42, 48
MOUTH_START,     MOUTH_END      = 48, 68

EAR_THRESHOLD = 0.21
MAR_THRESHOLD = 0.60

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

def draw_overlay(frame, avg_ear, mar, img_w):
    ear_color = (0, 0, 255) if avg_ear < EAR_THRESHOLD else (0, 255, 0)
    mar_color = (0, 0, 255) if mar > MAR_THRESHOLD      else (0, 255, 0)
    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, ear_color, 2)
    cv2.putText(frame, f"MAR: {mar:.3f}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, mar_color, 2)
    if avg_ear < EAR_THRESHOLD:
        cv2.putText(frame, "EYES CLOSING!", (img_w - 270, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if mar > MAR_THRESHOLD:
        cv2.putText(frame, "YAWNING!", (img_w - 210, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

def main():
    import os
    MODEL = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(MODEL):
        print("ERROR: shape_predictor_68_face_landmarks.dat not found!")
        print("Download it first — ask your guide for the download command.")
        return

    print("Loading dlib face detector and landmark predictor...")
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(MODEL)
    print("Loaded successfully!")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Try VideoCapture(1)")
        return

    print("Webcam open! Press q to quit.\n")
    print(f"{'Frame':>6} | {'L-EAR':>7} | {'R-EAR':>7} | {'Avg EAR':>8} | {'MAR':>7}")
    print("-" * 57)

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Cannot read frame.")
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

            draw_dots(frame, left_pts,  (0, 255, 255))
            draw_dots(frame, right_pts, (0, 255, 255))
            draw_dots(frame, mouth_pts, (255, 0, 255))

            x1 = faces[0].left()
            y1 = faces[0].top()
            x2 = faces[0].right()
            y2 = faces[0].bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

            draw_overlay(frame, avg_ear, mar, img_w)

            if frame_count % 5 == 0:
                print(f"{frame_count:>6} | {left_ear:>7.4f} | {right_ear:>7.4f} | "
                      f"{avg_ear:>8.4f} | {mar:>7.4f}")
        else:
            cv2.putText(frame, "No face detected - move closer",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 165, 255), 2)

        cv2.imshow("Phase 1 - EAR/MAR Monitor", frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone! Total frames: {frame_count}")
    print("Write down your EAR when eyes fully open - needed for Phase 2!")

if __name__ == "__main__":
    main()