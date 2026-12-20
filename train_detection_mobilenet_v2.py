import tensorflow as tf
from pathlib import Path

from detection_preprocessing_v2 import load_detection_data
from detection_mobilenet_model_v2 import build_detection_mobilenet_v2

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("Memuat dataset Detection V2...")
data = load_detection_data("mobilenet")

model = build_detection_mobilenet_v2()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/detection_mobilenet_v2_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger(
        "results/detection_mobilenet_v2_history.csv"
    )
]

print("\nMemulai training MobileNetV2 Detection V2...")

history = model.fit(
    data["train"],
    validation_data=data["val"],
    epochs=20,
    callbacks=callbacks
)

model.save("models/detection_mobilenet_v2_final.keras")

print("\n=== TRAINING SELESAI ===")
print(f"Epoch berjalan: {len(history.history['loss'])}")
print(f"Train accuracy terakhir: {history.history['accuracy'][-1]:.4f}")
print(f"Validation accuracy terakhir: {history.history['val_accuracy'][-1]:.4f}")
print(f"Validation loss terbaik: {min(history.history['val_loss']):.4f}")
