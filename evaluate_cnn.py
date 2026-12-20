import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from preprocessing import load_datasets, CLASS_NAMES

# Memuat dataset testing 9 kelas
_, _, test_ds = load_datasets("cnn")

# Memuat model CNN terbaik 9 kelas
model = tf.keras.models.load_model(
    "models/cnn_9class_best.keras"
)

# Mengambil label sebenarnya
y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

# Melakukan prediksi
y_prob = model.predict(test_ds)
y_pred = np.argmax(y_prob, axis=1)

# Menghitung akurasi
accuracy = accuracy_score(y_true, y_pred)

print("\n===== HASIL EVALUASI CNN 9 KELAS =====")
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    output_dict=True
)

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# Menyimpan hasil evaluasi
pd.DataFrame(report).transpose().to_csv(
    "results/cnn_9class_report.csv"
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv("results/cnn_9class_confusion_matrix.csv")

print("\nFile evaluasi berhasil disimpan:")
print("- results/cnn_9class_report.csv")
print("- results/cnn_9class_confusion_matrix.csv")
