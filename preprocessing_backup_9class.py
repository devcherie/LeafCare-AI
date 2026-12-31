from pathlib import Path
import tensorflow as tf

# Lokasi dataset baru dengan 9 kelas
DATA_DIR = Path("dataset/split_9class")

# Pengaturan gambar
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Mengambil nama kelas secara alfabetis
CLASS_NAMES = sorted(
    folder.name for folder in (DATA_DIR / "train").iterdir()
    if folder.is_dir()
)

NUM_CLASSES = len(CLASS_NAMES)


def load_datasets(model_type="cnn"):
    """
    Memuat dataset train, validation, dan test.

    model_type:
    - cnn: normalisasi piksel ke rentang 0 sampai 1
    - mobilenet: preprocessing khusus MobileNetV2
    """

    if model_type not in ("cnn", "mobilenet"):
        raise ValueError("model_type harus 'cnn' atau 'mobilenet'")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    # Preprocessing sesuai model
    if model_type == "cnn":
        preprocess = lambda images, labels: (
            tf.cast(images, tf.float32) / 255.0,
            labels
        )
    else:
        preprocess = lambda images, labels: (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                tf.cast(images, tf.float32)
            ),
            labels
        )

    train_ds = train_ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    val_ds = val_ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    test_ds = test_ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Mempercepat pengambilan data
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    print("Jumlah kelas:", NUM_CLASSES)
    print("Nama kelas:", CLASS_NAMES)

    train_ds, val_ds, test_ds = load_datasets("cnn")

    images, labels = next(iter(train_ds))

    print("\nPemeriksaan dataset CNN")
    print("Bentuk gambar:", images.shape)
    print("Bentuk label:", labels.shape)
    print("Nilai piksel minimum:", float(tf.reduce_min(images)))
    print("Nilai piksel maksimum:", float(tf.reduce_max(images)))
    print("\nPreprocessing berhasil!")
