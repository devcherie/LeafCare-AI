
import tensorflow as tf
from tensorflow.keras import layers, models

def build_mobilenet(input_shape=(224, 224, 3), num_classes=9):

    # Menggunakan MobileNetV2 dengan bobot ImageNet
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Membekukan bobot dasar MobileNetV2
    base_model.trainable = False

    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Augmentasi gambar
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),

        # Ekstraksi fitur MobileNetV2
        base_model,

        # Klasifikasi
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_mobilenet()

    print("ARSITEKTUR MOBILENETV2 LEAFCARE AI")
    model.summary()

    print("\nModel MobileNetV2 berhasil dibuat!")
