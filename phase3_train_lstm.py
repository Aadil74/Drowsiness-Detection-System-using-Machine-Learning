    # phase3_train_lstm.py
# Trains an LSTM model on the EAR/MAR sequence data
# Input:  data/X_sequences.npy, data/y_labels.npy
# Output: drowsiness_model.h5

import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ── Silence TensorFlow logs ───────────────────────────────────
tf.get_logger().setLevel('ERROR')

print("=" * 55)
print("  Phase 3 — LSTM Training")
print("=" * 55)

# ─────────────────────────────────────────────────────────────
# Step 1: Load Data
# ─────────────────────────────────────────────────────────────
print("\n[1/5] Loading data...")

X = np.load("data/X_sequences.npy")
y = np.load("data/y_labels.npy")

print(f"  X shape: {X.shape}  → (samples, timesteps, features)")
print(f"  y shape: {y.shape}  → (samples,)")
print(f"  Alert samples:  {int(np.sum(y == 0))}")
print(f"  Drowsy samples: {int(np.sum(y == 1))}")

# ─────────────────────────────────────────────────────────────
# Step 2: Split into Train / Test
# ─────────────────────────────────────────────────────────────
print("\n[2/5] Splitting into train/test sets (80/20)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y        # keeps class balance in both splits
)

print(f"  Train samples: {len(X_train)}")
print(f"  Test samples:  {len(X_test)}")

# ─────────────────────────────────────────────────────────────
# Step 3: Build the LSTM Model
# ─────────────────────────────────────────────────────────────
print("\n[3/5] Building LSTM model...")

model = Sequential([
    # LSTM layer — learns temporal patterns across 30 frames
    LSTM(64, input_shape=(X.shape[1], X.shape[2]), return_sequences=False),

    # Dropout — prevents overfitting
    Dropout(0.3),

    # Dense hidden layer
    Dense(32, activation='relu'),

    # Dropout again
    Dropout(0.2),

    # Output layer — sigmoid gives value between 0 and 1
    # Close to 0 = alert, Close to 1 = drowsy
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────────────────────
# Step 4: Train
# ─────────────────────────────────────────────────────────────
print("\n[4/5] Training...")

# EarlyStopping — stops training if model stops improving
# ModelCheckpoint — saves the best version automatically
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        filepath='drowsiness_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────────────────────
# Step 5: Evaluate
# ─────────────────────────────────────────────────────────────
print("\n[5/5] Evaluating on test set...")

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n  Test Accuracy: {accuracy * 100:.2f}%")
print(f"  Test Loss:     {loss:.4f}")

# Detailed report
y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()

print("\n  Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=["Alert (0)", "Drowsy (1)"]))

print("  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"  [[TN={cm[0][0]}  FP={cm[0][1]}]")
print(f"   [FN={cm[1][0]}  TP={cm[1][1]}]]")

print("\n" + "=" * 55)
print("  Training Complete!")
print(f"  Model saved to: drowsiness_model.h5")
print("=" * 55)
print("\nReady for Phase 4 — Live Inference!")