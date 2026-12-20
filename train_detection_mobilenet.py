import tensorflow as tf
from pathlib import Path

from detection_mobilenet_model import build_detection_mobilenet
from detection_preprocessing import load_detection_datasets

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("Memuat dataset...")
datasets, class_weights = load_detection_datasets("mobilenet")

model = build_detection_mobilenet()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/detection_mobilenet_fixed_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger(
        "results/detection_mobilenet_fixed_history.csv"
    )
]

print("\nMulai training ulang MobileNetV2...")

model.fit(
    datasets["train"],
    validation_data=datasets["val"],
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks
)

model.save("models/detection_mobilenet_fixed_final.keras")

print("\nTraining ulang MobileNetV2 selesai.")
print("Model terbaik: models/detection_mobilenet_fixed_best.keras")
print("Model final: models/detection_mobilenet_fixed_final.keras")
