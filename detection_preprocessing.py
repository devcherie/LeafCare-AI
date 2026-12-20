import tensorflow as tf
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

DATA_DIR = Path("dataset/detection")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = ["Mango_Leaf", "Not_Mango_Leaf"]

def load_detection_datasets(model_type="cnn"):
    if model_type not in ["cnn", "mobilenet"]:
        raise ValueError("model_type harus 'cnn' atau 'mobilenet'")

    datasets = {}

    for split in ["train", "val", "test"]:
        ds = tf.keras.utils.image_dataset_from_directory(
            DATA_DIR / split,
            class_names=CLASS_NAMES,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=(split == "train"),
            seed=42
        )

        if model_type == "cnn":
            ds = ds.map(
                lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
        else:
            ds = ds.map(
                lambda x, y: (
                    tf.keras.applications.mobilenet_v2.preprocess_input(
                        tf.cast(x, tf.float32)
                    ),
                    y
                ),
                num_parallel_calls=tf.data.AUTOTUNE
            )

        datasets[split] = ds.prefetch(tf.data.AUTOTUNE)

    # Class weight dihitung dari jumlah data training
    labels = []

    for _, batch_labels in datasets["train"]:
        labels.extend(batch_labels.numpy().tolist())

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=np.array(labels)
    )

    class_weights = {
        0: float(class_weights[0]),
        1: float(class_weights[1])
    }

    return datasets, class_weights


if __name__ == "__main__":
    datasets, class_weights = load_detection_datasets("cnn")

    print("\nUrutan kelas:", CLASS_NAMES)
    print("Class weight:", class_weights)

    for split, ds in datasets.items():
        total = sum(len(labels) for _, labels in ds)
        print(f"{split}: {total} gambar")

    print("\nPreprocessing deteksi berhasil.")
