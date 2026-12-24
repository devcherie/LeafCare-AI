import tensorflow as tf
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from detection_preprocessing_v2 import load_detection_data

MODELS = {
    "CNN": ("models/detection_cnn_v2_best.keras", "cnn"),
    "MobileNetV2": (
        "models/detection_mobilenet_v2_best.keras",
        "mobilenet"
    )
}

CLASS_NAMES = ["Mango_Leaf", "Not_Mango_Leaf"]

for model_name, (model_path, model_type) in MODELS.items():
    print("\n" + "=" * 55)
    print(f"EVALUASI {model_name.upper()} DETECTION V2")
    print("=" * 55)

    data = load_detection_data(model_type)
    test_ds = data["test"]

    model = tf.keras.models.load_model(model_path)

    y_true = np.concatenate([
        labels.numpy() for _, labels in test_ds
    ])

    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(cm)

    print("\nPrediksi benar:", np.sum(y_true == y_pred))
    print("Prediksi salah:", np.sum(y_true != y_pred))

print("\n=== EVALUASI KEDUA MODEL SELESAI ===")
