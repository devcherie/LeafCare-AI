from pathlib import Path
import tensorflow as tf

DATA_DIR = Path("dataset/detection_v2_clean")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = ["Mango_Leaf", "Not_Mango_Leaf"]

def load_detection_data(model_type):
    if model_type not in ["cnn", "mobilenet"]:
        raise ValueError("model_type harus 'cnn' atau 'mobilenet'")

    datasets = {}

    for split in ["train", "val", "test"]:
        ds = tf.keras.utils.image_dataset_from_directory(
            DATA_DIR / split,
            class_names=CLASS_NAMES,
            image_size=IMAGE_SIZE,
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
                    tf.keras.applications.mobilenet_v2.preprocess_input(x),
                    y
                ),
                num_parallel_calls=tf.data.AUTOTUNE
            )

        ds = ds.prefetch(tf.data.AUTOTUNE)
        datasets[split] = ds

    return datasets

if __name__ == "__main__":
    print("Memeriksa preprocessing CNN...")
    cnn_data = load_detection_data("cnn")

    print("Memeriksa preprocessing MobileNetV2...")
    mobilenet_data = load_detection_data("mobilenet")

    print("\n=== PEMERIKSAAN BERHASIL ===")
    print("Kelas:", CLASS_NAMES)

    for split in ["train", "val", "test"]:
        print(f"{split}: CNN dan MobileNetV2 siap")
