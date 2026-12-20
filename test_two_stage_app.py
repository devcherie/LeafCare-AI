import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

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

print("Memuat empat model...")

detectors = {
    "CNN": tf.keras.models.load_model(
        "models/detection_cnn_v2_best.keras"
    ),
    "MobileNetV2": tf.keras.models.load_model(
        "models/detection_mobilenet_v2_best.keras"
    )
}

classifiers = {
    "CNN": tf.keras.models.load_model(
        "models/legacy_8class/cnn_best.keras"
    ),
    "MobileNetV2": tf.keras.models.load_model(
        "models/legacy_8class/mobilenet_best.keras"
    )
}

print("Semua model berhasil dimuat.")

image_path = Path("dataset/daun_pepaya.jpg")
image = Image.open(image_path).convert("RGB").resize((224, 224))

raw = np.expand_dims(
    np.array(image, dtype=np.float32),
    axis=0
)

for model_type in ["CNN", "MobileNetV2"]:

    print(f"\n========== {model_type} ==========")

    if model_type == "CNN":
        image_array = raw / 255.0
    else:
        image_array = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(raw.copy())
        )

    detection = detectors[model_type].predict(
        image_array,
        verbose=0
    )[0]

    detection_classes = ["Mango_Leaf", "Not_Mango_Leaf"]
    detection_index = int(np.argmax(detection))

    print("Deteksi:")
    for name, probability in zip(detection_classes, detection):
        print(f"{name}: {probability * 100:.2f}%")

    print("Hasil deteksi:", detection_classes[detection_index])

    if detection_index == 0:
        classification = classifiers[model_type].predict(
            image_array,
            verbose=0
        )[0]

        index = int(np.argmax(classification))

        print("Klasifikasi penyakit:")
        print("Hasil:", CLASS_NAMES[index])
        print(f"Keyakinan: {classification[index] * 100:.2f}%")
    else:
        print("Klasifikasi penyakit dilewati.")

print("\nPengujian selesai.")
