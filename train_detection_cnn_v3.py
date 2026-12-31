import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from detection_preprocessing_v2 import load_detection_data
from detection_cnn_model_v3 import build_detection_cnn_v3

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("Memuat dataset...")
data = load_detection_data("cnn")

labels = np.concatenate([
    y.numpy() for _, y in data["train"]
])

classes = np.array([0, 1])
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=labels
)
class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

print("Class weights:", class_weights)
print("Membuat CNN V3...")

model = build_detection_cnn_v3()
model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/detection_cnn_v3_best.keras",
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
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger(
        "results/detection_cnn_v3_history.csv"
    )
]

print("\nMulai training CNN V3...")

history = model.fit(
    data["train"],
    validation_data=data["val"],
    epochs=20,
    class_weight=class_weights,
    callbacks=callbacks
)

model.save("models/detection_cnn_v3_final.keras")

print("\n=== TRAINING CNN V3 SELESAI ===")
print("Epoch berjalan:", len(history.history["loss"]))
print("Train accuracy:", history.history["accuracy"][-1])
print("Validation accuracy:", history.history["val_accuracy"][-1])
print("Validation loss terbaik:", min(history.history["val_loss"]))
