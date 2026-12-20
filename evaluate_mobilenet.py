
import tensorflow as tf
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from preprocessing import load_datasets, CLASS_NAMES

# Memuat dataset test 9 kelas
_, _, test_ds = load_datasets("mobilenet")

# Memuat model MobileNetV2 terbaik 9 kelas
model = tf.keras.models.load_model(
    "models/mobilenet_9class_best.keras"
)

# Mengambil label sebenarnya
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

# Melakukan prediksi
y_pred_prob = model.predict(test_ds)
y_pred = np.argmax(y_pred_prob, axis=1)

# Menghitung akurasi
accuracy = accuracy_score(y_true, y_pred)

print("\n===== HASIL EVALUASI MOBILENETV2 9 KELAS =====")
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Classification Report
report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    output_dict=True
)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
))

# Menyimpan Classification Report
pd.DataFrame(report).transpose().to_csv(
    "results/mobilenet_9class_report.csv"
)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Menyimpan Confusion Matrix
pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv("results/mobilenet_9class_confusion_matrix.csv")

print("\nHasil evaluasi berhasil disimpan!")

