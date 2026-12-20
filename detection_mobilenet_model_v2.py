import tensorflow as tf
from tensorflow.keras import layers, models

def build_detection_mobilenet_v2():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))

    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(2, activation="softmax")(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_detection_mobilenet_v2()
    model.summary()

    print("\nOutput model:", model.output_shape)
    print("Jumlah kelas:", model.output_shape[-1])
    print("Trainable params:", model.trainable_parameters if hasattr(model, "trainable_parameters") else sum(tf.size(v).numpy() for v in model.trainable_variables))
