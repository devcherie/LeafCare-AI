import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

IMAGE_PATH = Path(
    "/mnt/c/Users/INTAN/OneDrive/Desktop/Downloads/images.jpg"
)

MODELS = {
    "CNN": {
        "path": "models/detection_cnn_v2_best.keras",
        "type": "cnn"
    },
    "MobileNetV2": {
        "path": "models/detection_mobilenet_v2_best.keras",
        "type": "mobilenet"
    }
}

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Foto tidak ditemukan: {IMAGE_PATH}")

image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((224, 224))
image_array = np.array(image, dtype=np.float32)

print("Foto berhasil dimuat:", IMAGE_PATH.name)

for name, config in MODELS.items():
    model = tf.keras.models.load_model(config["path"])

    x = image_array.copy()

    if config["type"] == "cnn":
        x = x / 255.0
    else:
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    x = np.expand_dims(x, axis=0)

    probabilities = model.predict(x, verbose=0)[0]

    print(f"\n=== {name.upper()} ===")
    print(f"Mango Leaf: {probabilities[0] * 100:.2f}%")
    print(f"Not Mango Leaf: {probabilities[1] * 100:.2f}%")
    print("Hasil:", ["Mango_Leaf", "Not_Mango_Leaf"][np.argmax(probabilities)])

print("\nPengujian foto eksternal selesai.")
