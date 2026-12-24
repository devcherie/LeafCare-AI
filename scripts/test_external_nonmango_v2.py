import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMAGE_PATH = "dataset/daun_pepaya.jpg"

image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((224, 224))
image_array = np.array(image, dtype=np.float32)

cnn_input = np.expand_dims(image_array / 255.0, axis=0)
mobilenet_input = np.expand_dims(
    preprocess_input(image_array.copy()), axis=0
)

models = {
    "CNN": ("models/detection_cnn_v2_best.keras", cnn_input),
    "MOBILENETV2": (
        "models/detection_mobilenet_v2_best.keras",
        mobilenet_input
    )
}

class_names = ["Mango_Leaf", "Not_Mango_Leaf"]

for name, (model_path, input_data) in models.items():
    print(f"\n=== {name} ===")

    model = tf.keras.models.load_model(model_path)
    prediction = model.predict(input_data, verbose=0)[0]

    for i, class_name in enumerate(class_names):
        print(f"{class_name}: {prediction[i] * 100:.2f}%")

    print(f"Hasil: {class_names[np.argmax(prediction)]}")

print("\nPengujian foto daun pepaya selesai.")
