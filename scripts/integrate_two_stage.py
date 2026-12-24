from pathlib import Path

app_path = Path("app.py")
text = app_path.read_text(encoding="utf-8")


def replace_once(old, new, description):
    global text

    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Gagal mengubah {description}. "
            f"Bagian ditemukan {count} kali, seharusnya 1 kali."
        )

    text = text.replace(old, new, 1)
    print(f"[OK] {description}")


# ==========================================
# 1. LOAD DETECTION DAN CLASSIFICATION MODEL
# ==========================================

old_models = '''@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(
        "models/cnn_9class_best.keras"
    )

    mobilenet = tf.keras.models.load_model(
        "models/mobilenet_9class_best.keras"
    )

    return cnn, mobilenet
'''

new_models = '''@st.cache_resource
def load_models():
    # Tahap 1: deteksi daun mangga atau bukan
    detectors = {
        "CNN": tf.keras.models.load_model(
            "models/detection_cnn_v2_best.keras"
        ),
        "MobileNetV2": tf.keras.models.load_model(
            "models/detection_mobilenet_v2_best.keras"
        )
    }

    # Tahap 2: klasifikasi 8 kategori MLD24
    classifiers = {
        "CNN": tf.keras.models.load_model(
            "models/legacy_8class/cnn_best.keras"
        ),
        "MobileNetV2": tf.keras.models.load_model(
            "models/legacy_8class/mobilenet_best.keras"
        )
    }

    return detectors, classifiers
'''

replace_once(
    old_models,
    new_models,
    "Pemuatan empat model"
)


old_assignment = '''cnn_model, mobilenet_model = load_models()

MODELS = {
    "CNN": cnn_model,
    "MobileNetV2": mobilenet_model
}
'''

new_assignment = '''DETECTORS, MODELS = load_models()
'''

replace_once(
    old_assignment,
    new_assignment,
    "Pemisahan model deteksi dan klasifikasi"
)


# ==========================================
# 2. PREDICTION TWO-STAGE
# ==========================================

start = text.index("def prepare_image(")
end = text.index("\ndef evaluate_model(", start)

new_helpers = '''def prepare_image(image, model_type):
    image = image.convert("RGB").resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    if model_type == "CNN":
        image_array = image_array / 255.0
    else:
        image_array = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(image_array)
        )

    return image_array


def predict_image(image, model_type):
    """
    Prediksi dua tahap:

    Tahap 1:
        Mendeteksi apakah gambar merupakan daun mangga.

    Tahap 2:
        Jika daun mangga, klasifikasi 8 kategori penyakit MLD24.
    """

    image_array = prepare_image(
        image,
        model_type
    )

    # TAHAP 1: DETEKSI DAUN MANGGA
    detector = DETECTORS[model_type]

    detection_predictions = detector.predict(
        image_array,
        verbose=0
    )[0]

    detection_index = int(
        np.argmax(detection_predictions)
    )

    detection_classes = [
        "Mango_Leaf",
        "Not_Mango_Leaf"
    ]

    detection_class = detection_classes[detection_index]

    detection_confidence = float(
        detection_predictions[detection_index]
    )

    # Jika bukan daun mangga, hentikan proses
    if detection_class == "Not_Mango_Leaf":
        return (
            "Not_Mango_Leaf",
            detection_confidence,
            np.zeros(len(CLASS_NAMES), dtype=np.float32)
        )

    # TAHAP 2: KLASIFIKASI PENYAKIT MLD24
    classifier = MODELS[model_type]

    predictions = classifier.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index])

    return predicted_class, confidence, predictions

'''

text = text[:start] + new_helpers + text[end:]

print("[OK] Fungsi prediksi dua tahap")


# ==========================================
# 3. ARAHKAN DATASET EXPLORER KE MLD24
# ==========================================

replace_once(
    'folder = Path("dataset/split_9class/test") / class_name',
    'folder = Path("dataset/split/test") / class_name',
    "Lokasi gambar Dataset Explorer"
)


# ==========================================
# 4. PERBAIKI TOP 3 SCANNER
# ==========================================

old_scanner_top3 = '''                st.markdown("### 🏆 Tiga Prediksi Teratas")

                top_indices = np.argsort(predictions)[-3:][::-1]

                for index in top_indices:

                    class_name = CLASS_NAMES[index].replace("_", " ")
                    probability = float(predictions[index])

                    st.write(
                        f"**{class_name} — {probability * 100:.2f}%**"
                    )

                    st.progress(probability)
'''

new_scanner_top3 = '''                if predicted_class != "Not_Mango_Leaf":

                    st.markdown("### 🏆 Tiga Prediksi Teratas")

                    top_indices = np.argsort(predictions)[-3:][::-1]

                    for index in top_indices:

                        class_name = CLASS_NAMES[index].replace("_", " ")
                        probability = float(predictions[index])

                        st.write(
                            f"**{class_name} — {probability * 100:.2f}%**"
                        )

                        st.progress(probability)
'''

replace_once(
    old_scanner_top3,
    new_scanner_top3,
    "Tiga prediksi scanner"
)


# ==========================================
# 5. PERBAIKI TOP 3 DATASET EXPLORER
# ==========================================

old_dataset_top3 = '''                        top_indices = np.argsort(
                            result["predictions"]
                        )[-3:][::-1]

                        st.markdown("#### Tiga Prediksi Teratas")

                        for index in top_indices:

                            probability = result["predictions"][index]

                            st.write(
                                f"{CLASS_NAMES[index].replace('_', ' ')} "
                                f"— {probability * 100:.2f}%"
                            )

                            st.progress(float(probability))
'''

new_dataset_top3 = '''                        if predicted != "Not_Mango_Leaf":

                            top_indices = np.argsort(
                                result["predictions"]
                            )[-3:][::-1]

                            st.markdown("#### Tiga Prediksi Teratas")

                            for index in top_indices:

                                probability = result["predictions"][index]

                                st.write(
                                    f"{CLASS_NAMES[index].replace('_', ' ')} "
                                    f"— {probability * 100:.2f}%"
                                )

                                st.progress(float(probability))
'''

replace_once(
    old_dataset_top3,
    new_dataset_top3,
    "Tiga prediksi Dataset Explorer"
)


# ==========================================
# 6. PERBAIKI JUMLAH GAMBAR EVALUASI
# ==========================================

replace_once(
    "1.080 gambar test",
    "960 gambar test",
    "Keterangan jumlah data evaluasi"
)


# ==========================================
# 7. SIMPAN HASIL
# ==========================================

app_path.write_text(
    text,
    encoding="utf-8"
)

print("\\nIntegrasi dua tahap berhasil ditulis ke app.py.")
print("Backup tersedia di app_backup_sebelum_integrasi_v2.py")
