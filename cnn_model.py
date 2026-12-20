
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(input_shape=(224, 224, 3), num_classes=9):
    model = models.Sequential([
        layers.Input(shape=input_shape),
               
        # Augmentasi data saat training
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        # Blok konvolusi pertama
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Blok konvolusi kedua
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Blok konvolusi ketiga
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Klasifikasi layers.Flatten(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_cnn()

    print("ARSITEKTUR CNN LEAFCARE AI")
    model.summary()
    print("\nModel CNN berhasil dibuat!")
