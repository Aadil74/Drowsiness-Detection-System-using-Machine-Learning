# phase2b_build_sequences.py
# Converts alert.csv and drowsy.csv into numpy arrays for LSTM training
# Creates X_sequences.npy (shape: [samples, 30, 2]) and y_labels.npy

import numpy as np
import pandas as pd
import os

# ── Settings ─────────────────────────────────────────────────
WINDOW_SIZE  = 30      # 30 frames = ~1 second of data per sample
ALERT_CSV    = "data/alert.csv"
DROWSY_CSV   = "data/drowsy.csv"
OUTPUT_X     = "data/X_sequences.npy"
OUTPUT_Y     = "data/y_labels.npy"

# ─────────────────────────────────────────────────────────────
def make_sequences(df, window_size):
    """
    Slide a window of size `window_size` over the dataframe.
    Each window becomes one training sample of shape (30, 2).
    The label is taken from the last frame in the window.
    """
    X, y = [], []
    data   = df[["ear", "mar"]].values   # shape: (N, 2)
    labels = df["label"].values           # shape: (N,)

    for i in range(len(data) - window_size):
        window = data[i : i + window_size]    # shape: (30, 2)
        label  = labels[i + window_size - 1]  # label of last frame
        X.append(window)
        y.append(label)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Phase 2b — Building Sequence Dataset")
    print("=" * 55)

    # Check files exist
    for path in [ALERT_CSV, DROWSY_CSV]:
        if not os.path.exists(path):
            print(f"ERROR: {path} not found!")
            print("Run phase2a_collect_data.py first for both labels.")
            return

    # Load CSVs
    print(f"\nLoading {ALERT_CSV}...")
    alert_df  = pd.read_csv(ALERT_CSV)
    print(f"  Alert frames:  {len(alert_df)}")

    print(f"Loading {DROWSY_CSV}...")
    drowsy_df = pd.read_csv(DROWSY_CSV)
    print(f"  Drowsy frames: {len(drowsy_df)}")

    # Build sequences from each
    print(f"\nBuilding sequences with window size = {WINDOW_SIZE}...")
    X_alert,  y_alert  = make_sequences(alert_df,  WINDOW_SIZE)
    X_drowsy, y_drowsy = make_sequences(drowsy_df, WINDOW_SIZE)

    print(f"  Alert sequences:  {len(X_alert)}")
    print(f"  Drowsy sequences: {len(X_drowsy)}")

    # Combine and shuffle
    X = np.concatenate([X_alert, X_drowsy], axis=0)
    y = np.concatenate([y_alert, y_drowsy], axis=0)

    # Shuffle so alert and drowsy aren't in blocks
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    print(f"\nFinal dataset shape:")
    print(f"  X: {X.shape}   ← (samples, 30 frames, 2 features)")
    print(f"  y: {y.shape}   ← (samples,) — 0=alert, 1=drowsy")

    # Save
    os.makedirs("data", exist_ok=True)
    np.save(OUTPUT_X, X)
    np.save(OUTPUT_Y, y)

    print(f"\nSaved:")
    print(f"  {OUTPUT_X}")
    print(f"  {OUTPUT_Y}")
    print("\nPhase 2 complete! Ready for Phase 3 training.")
    print("=" * 55)


if __name__ == "__main__":
    main()