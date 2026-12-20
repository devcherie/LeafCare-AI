import tensorflow as tf
from pathlib import Path

from detection_cnn_model import build_detection_cnn
from detection_preprocessing import load_detection_datasets

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("Memuat dataset...")
datasets, class_weights = load_detection_datasets("cnn")

model = build_detection_cnn()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/detection_cnn_best.keras",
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
        "results/detection_cnn_history.csv"
    )
]

print("\nMulai training CNN deteksi...")
history = model.fit(
    datasets["train"],
    validation_data=datasets["val"],
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks
)

model.save("models/detection_cnn_final.keras")

print("\nTraining CNN deteksi selesai.")
print("Model terbaik: models/detection_cnn_best.keras")
print("Model final: models/detection_cnn_final.keras")
print("Riwayat training: results/detection_cnn_history.csv")
