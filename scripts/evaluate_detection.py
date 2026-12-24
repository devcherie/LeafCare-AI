import tensorflow as tf
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from detection_preprocessing import load_detection_datasets

CLASS_NAMES = ["Mango_Leaf", "Not_Mango_Leaf"]

MODELS = {
    "CNN": "models/detection_cnn_best.keras",
    "MobileNetV2": "models/detection_mobilenet_fixed_best.keras"
}

for model_name, model_path in MODELS.items():
    print("\n" + "=" * 60)
    print(f"EVALUASI {model_name}")
    print("=" * 60)

    model = tf.keras.models.load_model(model_path)

    model_type = "cnn" if model_name == "CNN" else "mobilenet"
    datasets, _ = load_detection_datasets(model_type)

    y_true = []
    y_pred = []

    for images, labels in datasets["test"]:
        predictions = model.predict(images, verbose=0)

        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(predictions, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)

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
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nEvaluasi kedua model selesai.")
