

from pathlib import Path
import tensorflow as tf

from preprocessing import load_datasets, NUM_CLASSES
from cnn_model import build_cnn

# Memuat dataset
train_ds, val_ds, test_ds = load_datasets("cnn")

# Membuat model
model = build_cnn(num_classes=NUM_CLASSES)

# Menyiapkan folder penyimpanan
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# Callback training
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/cnn_9class_best.keras",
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
        "results/cnn_9class_history.csv"
    )
]

# Training CNN
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks
)

# Simpan model akhir
model.save("models/cnn_9class_final.keras")

print("\nTRAINING CNN SELESAI!")
print("Model terbaik: models/cnn_9class_best.keras")
print("Model akhir: models/cnn_9class_final.keras")
print("Riwayat training: results/cnn_9class_history.csv")
