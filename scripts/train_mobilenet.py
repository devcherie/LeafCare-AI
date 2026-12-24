import tensorflow as tf
from preprocessing import load_datasets
from mobilenet_model import build_mobilenet

# Memuat dataset dengan preprocessing MobileNetV2
train_ds, val_ds, test_ds = load_datasets("mobilenet")

# Membuat model
model = build_mobilenet()

# Membuat folder hasil jika belum ada
import os
os.makedirs("results", exist_ok=True)

# Callback untuk menyimpan model terbaik
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/mobilenet_9class_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        "results/mobilenet_9class_history.csv"
    )
]

# Proses training
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks
)

# Menyimpan model akhir
model.save("models/mobilenet_9class_final.keras")

print("\nTRAINING MOBILENETV2 SELESAI!")
