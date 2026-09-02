# kaggle_to_csv.py
# Extracts EAR and MAR from dataset images using dlib
# Converts image folders → alert.csv and drowsy.csv
# Then builds X_sequences.npy and y_labels.npy for training

import os
import cv2
import dlib
import numpy as np
import csv
import pandas as pd
from scipy.spatial import distance as dist

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ─────────────────────────────────────────────────────────────
# Paths — adjust if your folder name is slightly different
# ─────────────────────────────────────────────────────────────
DATASET_BASE = "Driver Drowsiness Dataset (DDD)"
DROWSY_FOLDER    = os.path.join(DATASET_BASE, "Drowsy")
NON_DROWSY_FOLDER = os.path.join(DATASET_BASE, "Non Drowsy")

OUTPUT_ALERT_CSV  = "data/alert_kaggle.csv"
OUTPUT_DROWSY_CSV = "data/drowsy_kaggle.csv"
WINDOW_SIZE       = 30

# ─────────────────────────────────────────────────────────────
# Landmark indices
# ─────────────────────────────────────────────────────────────
RIGHT_EYE_START, RIGHT_EYE_END = 36, 42
LEFT_EYE_START,  LEFT_EYE_END  = 42, 48
MOUTH_START,     MOUTH_END      = 48, 68

# ─────────────────────────────────────────────────────────────
# Math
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
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def compute_MAR(mouth_pts):
    A = dist.euclidean(mouth_pts[2],  mouth_pts[10])
    B = dist.euclidean(mouth_pts[4],  mouth_pts[8])
    C = dist.euclidean(mouth_pts[0],  mouth_pts[6])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

# ─────────────────────────────────────────────────────────────
# Process one folder of images → CSV
# ─────────────────────────────────────────────────────────────
def process_folder(folder_path, label, output_csv, detector, predictor):
    print(f"\nProcessing: {folder_path}")
    print(f"Label: {label} ({'Alert' if label == 0 else 'Drowsy'})")

    # Get all image files
    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp')
    images = [f for f in os.listdir(folder_path)
              if f.lower().endswith(valid_ext)]
    images.sort()

    print(f"Found {len(images)} images")

    saved   = 0
    skipped = 0

    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['ear', 'mar', 'label'])

        for i, img_name in enumerate(images):
            img_path = os.path.join(folder_path, img_name)

            # Load image
            frame = cv2.imread(img_path)
            if frame is None:
                skipped += 1
                continue

            # Convert to grayscale for dlib
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect face — try upsample=1 for small images
            faces = detector(gray, 1)

            if len(faces) == 0:
                # Try with upsample=2 for very small images
                faces = detector(gray, 2)

            if len(faces) > 0:
                shape = predictor(gray, faces[0])

                left_pts  = get_points(shape, LEFT_EYE_START,  LEFT_EYE_END)
                right_pts = get_points(shape, RIGHT_EYE_START, RIGHT_EYE_END)
                mouth_pts = get_points(shape, MOUTH_START,      MOUTH_END)

                left_ear  = compute_EAR(left_pts)
                right_ear = compute_EAR(right_pts)
                avg_ear   = (left_ear + right_ear) / 2.0
                mar       = compute_MAR(mouth_pts)

                writer.writerow([round(avg_ear, 6),
                                 round(mar, 6),
                                 label])
                saved += 1
            else:
                skipped += 1

            # Progress update every 100 images
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(images)} | "
                      f"Saved: {saved} | Skipped: {skipped}")

    print(f"\nDone!")
    print(f"  Saved:   {saved} rows to {output_csv}")
    print(f"  Skipped: {skipped} images (no face detected)")
    return saved

# ─────────────────────────────────────────────────────────────
# Build sequences from CSV
# ─────────────────────────────────────────────────────────────
def make_sequences(df, window_size):
    X, y = [], []
    data   = df[['ear', 'mar']].values
    labels = df['label'].values

    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(labels[i + window_size - 1])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Kaggle Dataset → Training Data Converter")
    print("=" * 55)

    # Check folders exist
    if not os.path.exists(DROWSY_FOLDER):
        print(f"ERROR: Could not find {DROWSY_FOLDER}")
        print("Make sure you extracted the dataset to your project folder")
        print(f"Expected path: {os.path.abspath(DROWSY_FOLDER)}")
        return

    if not os.path.exists(NON_DROWSY_FOLDER):
        print(f"ERROR: Could not find {NON_DROWSY_FOLDER}")
        return

    # Check dlib model
    if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
        print("ERROR: shape_predictor_68_face_landmarks.dat not found!")
        return

    # Create data folder
    os.makedirs("data", exist_ok=True)

    # Load dlib
    print("\nLoading dlib detectors...")
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(
                    "shape_predictor_68_face_landmarks.dat")
    print("Loaded!")

    # Process both folders
    alert_saved  = process_folder(
        NON_DROWSY_FOLDER, 0,
        OUTPUT_ALERT_CSV, detector, predictor)

    drowsy_saved = process_folder(
        DROWSY_FOLDER, 1,
        OUTPUT_DROWSY_CSV, detector, predictor)

    if alert_saved == 0 or drowsy_saved == 0:
        print("\nERROR: No data was extracted!")
        print("The images may not contain detectable faces.")
        return

    # ── Combine with your personal recordings if they exist ──
    print("\n" + "=" * 55)
    print("  Building sequences...")
    print("=" * 55)

    alert_dfs  = []
    drowsy_dfs = []

    # Add kaggle data
    alert_dfs.append(pd.read_csv(OUTPUT_ALERT_CSV))
    drowsy_dfs.append(pd.read_csv(OUTPUT_DROWSY_CSV))

    # Add your personal recordings if they exist
    for f in ["data/alert.csv", "data/alert2.csv"]:
        if os.path.exists(f):
            df = pd.read_csv(f)
            alert_dfs.append(df)
            print(f"  Also including {f}: {len(df)} frames")

    for f in ["data/drowsy.csv", "data/drowsy2.csv"]:
        if os.path.exists(f):
            df = pd.read_csv(f)
            drowsy_dfs.append(df)
            print(f"  Also including {f}: {len(df)} frames")

    alert_df  = pd.concat(alert_dfs).reset_index(drop=True)
    drowsy_df = pd.concat(drowsy_dfs).reset_index(drop=True)

    print(f"\nTotal alert frames:  {len(alert_df)}")
    print(f"Total drowsy frames: {len(drowsy_df)}")

    # Build sequences
    X_alert,  y_alert  = make_sequences(alert_df,  WINDOW_SIZE)
    X_drowsy, y_drowsy = make_sequences(drowsy_df, WINDOW_SIZE)

    X = np.concatenate([X_alert,  X_drowsy], axis=0)
    y = np.concatenate([y_alert,  y_drowsy], axis=0)

    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    print(f"\nFinal dataset:")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Alert:   {int(np.sum(y == 0))}")
    print(f"  Drowsy:  {int(np.sum(y == 1))}")

    # Save
    np.save("data/X_sequences.npy", X)
    np.save("data/y_labels.npy",    y)

    print("\nSaved:")
    print("  data/X_sequences.npy")
    print("  data/y_labels.npy")
    print("\n" + "=" * 55)
    print("  Done! Now run phase3_train_lstm.py")
    print("=" * 55)

if __name__ == "__main__":
    main()