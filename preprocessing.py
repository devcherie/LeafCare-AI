from pathlib import Path
import tensorflow as tf

# Dataset utama MLD24 dengan 8 kelas
DATA_DIR = Path("dataset/split")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Urutan kelas harus konsisten dengan model klasifikasi MLD24
CLASS_NAMES = [
    "Anthracnose",
    "Bacterial_Canker",
    "Cutting_Weevil",
    "Die_Back",
    "Gall_Midge",
    "Healthy",
    "Powdery_Mildew",
    "Sooty_Mould"
]

NUM_CLASSES = len(CLASS_NAMES)


def load_datasets(model_type="cnn"):
    """
    Memuat dataset MLD24 train, validation, dan test.

    CNN:
        Normalisasi piksel ke rentang 0 sampai 1.

    MobileNetV2:
        Menggunakan preprocess_input MobileNetV2.
    """

    if model_type not in ("cnn", "mobilenet"):
        raise ValueError(
            "model_type harus 'cnn' atau 'mobilenet'"
        )

    # Pastikan semua folder kelas tersedia
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            folder = DATA_DIR / split / class_name

            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Folder dataset tidak ditemukan: {folder}"
                )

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

    if model_type == "cnn":
        def preprocess(images, labels):
            return (
                tf.cast(images, tf.float32) / 255.0,
                labels
            )
    else:
        def preprocess(images, labels):
            return (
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

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    print("Jumlah kelas:", NUM_CLASSES)
    print("Nama kelas:", CLASS_NAMES)
    print("Lokasi dataset:", DATA_DIR)

    train_ds, val_ds, test_ds = load_datasets("cnn")

    images, labels = next(iter(train_ds))

    print("\nPemeriksaan dataset CNN")
    print("Bentuk gambar:", images.shape)
    print("Bentuk label:", labels.shape)
    print("Nilai piksel minimum:", float(tf.reduce_min(images)))
    print("Nilai piksel maksimum:", float(tf.reduce_max(images)))

    print("\nJumlah batch:")
    print("Train:", tf.data.experimental.cardinality(train_ds).numpy())
    print("Validation:", tf.data.experimental.cardinality(val_ds).numpy())
    print("Test:", tf.data.experimental.cardinality(test_ds).numpy())

    print("\nPreprocessing MLD24 berhasil!")
