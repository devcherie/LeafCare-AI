import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import load_datasets, CLASS_NAMES

RESULTS_DIR = Path("results/final_8class")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "CNN": {
        "dataset_type": "cnn",
        "path": "models/legacy_8class/cnn_best.keras"
    },
    "MobileNetV2": {
        "dataset_type": "mobilenet",
        "path": "models/legacy_8class/mobilenet_best.keras"
    }
}

comparison = []

def evaluate_model(name, config):
    print(f"\n{'=' * 55}")
    print(f"EVALUASI {name.upper()}")
    print("=" * 55)

    _, _, test_ds = load_datasets(config["dataset_type"])

    model = tf.keras.models.load_model(config["path"])

    y_true = np.concatenate([
        labels.numpy() for _, labels in test_ds
    ])

    y_prob = model.predict(test_ds, verbose=1)

    if y_prob.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            f"Output model {name} memiliki {y_prob.shape[1]} kelas, "
            f"seharusnya {len(CLASS_NAMES)} kelas."
        )

    y_pred = np.argmax(y_prob, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    print(f"\nJumlah data test: {len(y_true)}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print("\nCLASSIFICATION REPORT")
    print(report_text)

    print("CONFUSION MATRIX")
    print(cm)

    report_dict_df = pd.DataFrame(report_dict).transpose()
    report_dict_df.to_csv(
        RESULTS_DIR / f"{name.lower()}_report.csv"
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        RESULTS_DIR / f"{name.lower()}_confusion_matrix.csv"
    )

    comparison.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": report_dict["macro avg"]["precision"],
        "Macro Recall": report_dict["macro avg"]["recall"],
        "Macro F1": report_dict["macro avg"]["f1-score"],
        "Weighted F1": report_dict["weighted avg"]["f1-score"]
    })


for model_name, config in MODELS.items():
    evaluate_model(model_name, config)

comparison_df = pd.DataFrame(comparison)
comparison_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 55)
print("PERBANDINGAN CNN DAN MOBILENETV2")
print("=" * 55)
print(comparison_df.to_string(index=False))

print("\nSemua hasil evaluasi tersimpan di:")
print(RESULTS_DIR.resolve())
