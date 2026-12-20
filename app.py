import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random

from pathlib import Path
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import load_datasets, CLASS_NAMES


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="LeafCare AI | Mango Leaf Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --green: #496b50;
    --dark: #294333;
    --sage: #dce8d8;
    --cream: #faf9f4;
}

.stApp {
    background: #faf9f4;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    color: #294333;
    font-family: 'Playfair Display', serif !important;
}

p, label, span, div {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, footer, header {
    visibility: hidden;
}

/* HERO */
.hero {
    background: linear-gradient(120deg, #e3eddf, #f4eee2);
    border-radius: 28px;
    padding: 42px 45px;
    margin-bottom: 28px;
    border: 1px solid #e1e8dc;
    position: relative;
    overflow: hidden;
}

.hero-tag {
    display: inline-block;
    background: #ffffffb8;
    color: #496b50;
    padding: 7px 15px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 48px;
    margin: 18px 0 8px 0;
    color: #294333;
}

.hero p {
    color: #657767;
    font-size: 15px;
    max-width: 600px;
    line-height: 1.8;
}

.hero-decoration {
    position: absolute;
    right: 45px;
    top: 25px;
    font-size: 110px;
    opacity: 0.75;
}

/* SECTION */
.section-label {
    color: #779078;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 27px;
    color: #294333;
    margin-bottom: 18px;
}

/* CARDS */
.info-card {
    background: white;
    border: 1px solid #e8e9df;
    border-radius: 20px;
    padding: 22px;
    min-height: 130px;
    box-shadow: 0 5px 18px #29433308;
}

.info-card .card-icon {
    font-size: 25px;
    margin-bottom: 12px;
}

.info-card .card-title {
    color: #819080;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .5px;
}

.info-card .card-value {
    color: #294333;
    font-size: 23px;
    font-weight: 800;
    margin-top: 5px;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: #f0f1e9;
    padding: 8px;
    border-radius: 16px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 12px;
    color: #667767;
    font-weight: 700;
    padding: 12px 22px;
}

.stTabs [aria-selected="true"] {
    background: #496b50 !important;
    color: white !important;
}

/* BUTTON */
.stButton > button {
    background: #496b50;
    color: white;
    border: none;
    border-radius: 13px;
    padding: 12px 24px;
    font-weight: 700;
    transition: .2s;
    width: 100%;
}

.stButton > button:hover {
    background: #294333;
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* UPLOADER */
[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #b7c9b3;
    border-radius: 20px;
    padding: 15px;
}

/* METRIC */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e8e9df;
    border-radius: 17px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #758575;
}

[data-testid="stMetricValue"] {
    color: #294333;
}

/* RESULT */
.result-card {
    background: linear-gradient(135deg, #e4eddf, #f7f4e9);
    border: 1px solid #dce7d8;
    border-radius: 22px;
    padding: 25px;
    margin: 15px 0;
}

.result-name {
    color: #294333;
    font-family: 'Playfair Display', serif;
    font-size: 28px;
    font-weight: 700;
}

.result-confidence {
    color: #496b50;
    font-size: 34px;
    font-weight: 800;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #879184;
    font-size: 12px;
    border-top: 1px solid #e8e9df;
    margin-top: 40px;
}

.stProgress > div > div > div > div {
    background-color: #779878;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HERO HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">🌱 AI POWERED PLANT HEALTH</div>
    <div class="hero-decoration">🌿</div>
    <h1>LeafCare AI</h1>
    <p>
        Kenali kesehatan daun mangga dengan teknologi
        Deep Learning. Unggah gambar, pilih model AI,
        dan temukan hasil klasifikasinya.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# CLASS INFORMATION
# ==========================================

CLASS_INFO = {
    "Anthracnose":
        "Penyakit antraknosa yang dapat menyebabkan bercak pada daun.",

    "Bacterial_Canker":
        "Penyakit kanker bakteri pada tanaman mangga.",

    "Cutting_Weevil":
        "Kerusakan daun akibat serangan kumbang pemotong.",

    "Die_Back":
        "Penyakit yang menyebabkan bagian tanaman mengering atau mati.",

    "Gall_Midge":
        "Kerusakan daun akibat serangan lalat puru.",

    "Healthy":
        "Daun terdeteksi dalam kondisi sehat.",

    "Not_Mango_Leaf":
        "Gambar tidak dikenali sebagai daun mangga berdasarkan kelas yang dipelajari model.",

    "Powdery_Mildew":
        "Penyakit embun tepung yang ditandai lapisan putih pada daun.",

    "Sooty_Mould":
        "Penyakit jamur jelaga yang menimbulkan lapisan gelap pada daun."
}


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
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


@st.cache_resource
def load_test_data(model_type):
    _, _, test_ds = load_datasets(model_type)
    return test_ds


DETECTORS, MODELS = load_models()


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def prepare_image(image, model_type):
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


def evaluate_model(model_type):
    model = MODELS[model_type]

    dataset_type = (
        "cnn" if model_type == "CNN"
        else "mobilenet"
    )

    test_ds = load_test_data(dataset_type)

    y_true = np.concatenate([
        labels.numpy()
        for images, labels in test_ds
    ])

    y_pred_prob = model.predict(
        test_ds,
        verbose=0
    )

    y_pred = np.argmax(
        y_pred_prob,
        axis=1
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred
    )

    return {
        "accuracy": accuracy,
        "report": report,
        "matrix": matrix,
        "y_true": y_true,
        "y_pred": y_pred
    }


def get_test_images(class_name):
    folder = Path("dataset/split/test") / class_name

    extensions = ["*.jpg", "*.jpeg", "*.png"]

    image_paths = []

    for extension in extensions:
        image_paths.extend(folder.glob(extension))

    return sorted(image_paths)


# ==========================================
# MODEL SELECTOR
# ==========================================

st.markdown(
    '<div class="section-label">MODEL SELECTION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">Pilih model AI yang ingin digunakan</div>',
    unsafe_allow_html=True
)

model_choice = st.selectbox(
    "Model Deep Learning",
    ["MobileNetV2", "CNN"]
)

model_description = (
    "Transfer Learning dengan MobileNetV2"
    if model_choice == "MobileNetV2"
    else "Custom Convolutional Neural Network"
)

st.caption(f"🧠 Model aktif: **{model_description}**")


# ==========================================
# MAIN NAVIGATION
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "🍃 Cek Kesehatan Daun",
    "🖼️ Eksplorasi Dataset",
    "📊 Evaluasi Performa Model"
])


# ==========================================
# TAB 1: PLANT SCANNER
# ==========================================

with tab1:

    st.markdown(
        '<div class="section-label">IMAGE CLASSIFICATION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Scan kesehatan daun mangga</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unggah foto daun untuk mengetahui kategori kondisi "
        "daun berdasarkan prediksi model AI."
    )

    uploaded_file = st.file_uploader(
        "Unggah gambar daun atau gambar lainnya",
        type=["jpg", "jpeg", "png"],
        key="scanner_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col_image, col_result = st.columns(
            [1, 1.2],
            gap="large"
        )

        with col_image:
            st.image(
                image,
                caption="Gambar yang diunggah",
                use_container_width=True
            )

        with col_result:

            st.markdown("### 🌿 Pratinjau Gambar")

            st.write(
                f"Gambar akan dianalisis menggunakan model {model_choice}."
            )

            if st.button(
                "✨ Analisis Gambar",
                key="scan_button"
            ):

                with st.spinner("AI sedang menganalisis gambar..."):

                    predicted_class, confidence, predictions = predict_image(
                        image,
                        model_choice
                    )

                    st.session_state["scanner_result"] = {
                        "class": predicted_class,
                        "confidence": confidence,
                        "predictions": predictions.tolist(),
                        "model": model_choice
                    }

        if "scanner_result" in st.session_state:

            result = st.session_state["scanner_result"]

            if result["model"] == model_choice:

                predicted_class = result["class"]
                confidence = result["confidence"]
                predictions = np.array(result["predictions"])

                st.markdown("---")

                st.markdown(
                    '<div class="section-label">ANALYSIS RESULT</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    '<div class="section-heading">Hasil identifikasi gambar</div>',
                    unsafe_allow_html=True
                )

                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size:14px;color:#71816f;font-weight:700;">
                        🌱 HASIL PREDIKSI
                    </div>
                    <div class="result-name">
                        {predicted_class.replace("_", " ")}
                    </div>
                    <div style="margin-top:12px;color:#71816f;">
                        Tingkat Keyakinan Model
                    </div>
                    <div class="result-confidence">
                        {confidence * 100:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.info(CLASS_INFO[predicted_class])

                if predicted_class == "Not_Mango_Leaf":
                    st.warning(
                        "Model mengelompokkan gambar ini sebagai "
                        "bukan daun mangga berdasarkan contoh yang "
                        "dipelajari. Hasil ini bukan jaminan bahwa "
                        "semua gambar di luar dataset dapat dikenali."
                    )

                if predicted_class != "Not_Mango_Leaf":

                    st.markdown("### 🏆 Tiga Prediksi Teratas")

                    top_indices = np.argsort(predictions)[-3:][::-1]

                    for index in top_indices:

                        class_name = CLASS_NAMES[index].replace("_", " ")
                        probability = float(predictions[index])

                        st.write(
                            f"**{class_name} — {probability * 100:.2f}%**"
                        )

                        st.progress(probability)

            else:
                st.info(
                    "Model yang dipilih berubah. "
                    "Silakan analisis gambar kembali."
                )

    else:

        st.markdown("""
        <div style="
            background:#f0f3eb;
            border:1px solid #e0e8dc;
            border-radius:18px;
            padding:25px;
            text-align:center;
            margin-top:15px;
        ">
            <div style="font-size:40px;">🍃</div>
            <div style="font-weight:800;color:#496b50;font-size:17px;">
                Siap untuk memulai?
            </div>
            <div style="color:#849081;font-size:13px;margin-top:5px;">
                Unggah gambar untuk memulai proses klasifikasi.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# TAB 2: DATASET EXPLORER
# ==========================================

with tab2:

    st.markdown(
        '<div class="section-label">DATASET EXPLORER</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Eksplorasi gambar dataset</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Coba model menggunakan gambar dari dataset test. "
        "Bandingkan label sebenarnya dengan hasil prediksi AI."
    )

    selected_class = st.selectbox(
        "Pilih kategori gambar",
        CLASS_NAMES,
        key="dataset_class"
    )

    image_paths = get_test_images(selected_class)

    col_info1, col_info2 = st.columns(2)

    col_info1.metric(
        "Kategori dipilih",
        selected_class.replace("_", " ")
    )

    col_info2.metric(
        "Jumlah gambar test",
        len(image_paths)
    )

    if image_paths:

        if st.button(
            "🎲 Ambil Gambar Secara Acak",
            key="random_dataset"
        ):

            selected_path = random.choice(image_paths)

            st.session_state["dataset_image"] = str(
                selected_path
            )

            st.session_state.pop(
                "dataset_result",
                None
            )

        if "dataset_image" in st.session_state:

            selected_path = Path(
                st.session_state["dataset_image"]
            )

            if selected_path.parent.name != selected_class:

                st.info(
                    "Kategori berubah. Silakan ambil gambar acak kembali."
                )

            else:

                dataset_image = Image.open(
                    selected_path
                ).convert("RGB")

                st.markdown("---")

                col_image, col_prediction = st.columns(
                    [1, 1.2],
                    gap="large"
                )

                with col_image:

                    st.image(
                        dataset_image,
                        caption="Gambar dari dataset test",
                        use_container_width=True
                    )

                with col_prediction:

                    st.markdown("### Informasi Gambar")

                    st.write(
                        f"**Label sebenarnya:** "
                        f"{selected_class.replace('_', ' ')}"
                    )

                    st.write(
                        f"**Model yang digunakan:** {model_choice}"
                    )

                    if st.button(
                        "🔍 Uji Gambar Ini",
                        key="test_dataset_button"
                    ):

                        with st.spinner(
                            "Sedang menguji gambar..."
                        ):

                            predicted_class, confidence, predictions = (
                                predict_image(
                                    dataset_image,
                                    model_choice
                                )
                            )

                            st.session_state["dataset_result"] = {
                                "class": predicted_class,
                                "confidence": confidence,
                                "predictions": predictions.tolist(),
                                "model": model_choice,
                                "actual": selected_class
                            }

                if "dataset_result" in st.session_state:

                    result = st.session_state["dataset_result"]

                    if (
                        result["model"] == model_choice
                        and result["actual"] == selected_class
                    ):

                        predicted = result["class"]
                        actual = result["actual"]

                        st.markdown("---")
                        st.markdown("### Hasil Pengujian")

                        col_actual, col_predicted = st.columns(2)

                        col_actual.metric(
                            "Label Sebenarnya",
                            actual.replace("_", " ")
                        )

                        col_predicted.metric(
                            "Prediksi Model",
                            predicted.replace("_", " ")
                        )

                        if actual == predicted:

                            st.success(
                                "Benar! Prediksi model sesuai dengan label sebenarnya."
                            )

                        else:

                            st.error(
                                "Prediksi belum tepat. Label sebenarnya "
                                "berbeda dengan hasil model."
                            )

                        st.write(
                            f"**Tingkat keyakinan:** "
                            f"{result['confidence'] * 100:.2f}%"
                        )

                        if predicted != "Not_Mango_Leaf":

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

                    else:

                        st.info(
                            "Silakan uji gambar kembali untuk model "
                            "yang sedang dipilih."
                        )

    else:

        st.warning(
            "Tidak ditemukan gambar pada kategori ini. "
            "Periksa kembali folder dataset test."
        )


# ==========================================
# TAB 3: MODEL EVALUATION
# ==========================================

with tab3:

    st.markdown(
        '<div class="section-label">MODEL PERFORMANCE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Evaluasi performa model</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Bandingkan performa CNN dan MobileNetV2 menggunakan "
        "960 gambar test yang tidak digunakan selama training."
    )

    st.warning(
        "Evaluasi menggunakan dataset test terpisah. "
        "Kedua model diuji pada data yang sama."
    )

    if st.button(
        "🚀 Evaluasi Kedua Model",
        key="evaluate_both"
    ):

        with st.spinner(
            "Sedang mengevaluasi CNN dan MobileNetV2. Mohon tunggu..."
        ):

            cnn_result = evaluate_model("CNN")
            mobilenet_result = evaluate_model("MobileNetV2")

            st.session_state["comparison_result"] = {
                "CNN": {
                    "accuracy": cnn_result["accuracy"],
                    "report": cnn_result["report"],
                    "matrix": cnn_result["matrix"].tolist()
                },
                "MobileNetV2": {
                    "accuracy": mobilenet_result["accuracy"],
                    "report": mobilenet_result["report"],
                    "matrix": mobilenet_result["matrix"].tolist()
                }
            }

    if "comparison_result" in st.session_state:

        results = st.session_state["comparison_result"]

        cnn_result = results["CNN"]
        mobilenet_result = results["MobileNetV2"]

        st.markdown("---")
        st.markdown("### 📈 Perbandingan Hasil Kedua Model")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### CNN")

            st.metric(
                "Test Accuracy",
                f"{cnn_result['accuracy'] * 100:.2f}%"
            )

            st.metric(
                "Macro Precision",
                f"{cnn_result['report']['macro avg']['precision'] * 100:.2f}%"
            )

            st.metric(
                "Macro Recall",
                f"{cnn_result['report']['macro avg']['recall'] * 100:.2f}%"
            )

            st.metric(
                "Macro F1-score",
                f"{cnn_result['report']['macro avg']['f1-score'] * 100:.2f}%"
            )

        with col2:

            st.markdown("#### MobileNetV2")

            st.metric(
                "Test Accuracy",
                f"{mobilenet_result['accuracy'] * 100:.2f}%"
            )

            st.metric(
                "Macro Precision",
                f"{mobilenet_result['report']['macro avg']['precision'] * 100:.2f}%"
            )

            st.metric(
                "Macro Recall",
                f"{mobilenet_result['report']['macro avg']['recall'] * 100:.2f}%"
            )

            st.metric(
                "Macro F1-score",
                f"{mobilenet_result['report']['macro avg']['f1-score'] * 100:.2f}%"
            )

        st.markdown("---")
        st.markdown("### 🏆 Kesimpulan Perbandingan")

        accuracy_difference = (
            mobilenet_result["accuracy"]
            - cnn_result["accuracy"]
        ) * 100

        if accuracy_difference > 0:

            st.success(
                f"MobileNetV2 memiliki accuracy lebih tinggi "
                f"{accuracy_difference:.2f} poin persentase "
                f"dibandingkan CNN."
            )

        elif accuracy_difference < 0:

            st.success(
                f"CNN memiliki accuracy lebih tinggi "
                f"{abs(accuracy_difference):.2f} poin persentase "
                f"dibandingkan MobileNetV2."
            )

        else:

            st.info(
                "Kedua model memperoleh accuracy yang sama."
            )

        st.markdown("---")
        st.markdown("### 📋 Laporan Hasil Klasifikasi")
        st.write(
            "Tabel berikut menunjukkan performa model pada masing-masing kelas."
        )

        st.markdown("#### CNN")

        cnn_report_df = pd.DataFrame(
            cnn_result["report"]
        ).transpose()

        st.dataframe(
            cnn_report_df.style.format({
                "precision": "{:.4f}",
                "recall": "{:.4f}",
                "f1-score": "{:.4f}"
            }),
            use_container_width=True
        )

        st.markdown("#### MobileNetV2")

        mobilenet_report_df = pd.DataFrame(
            mobilenet_result["report"]
        ).transpose()

        st.dataframe(
            mobilenet_report_df.style.format({
                "precision": "{:.4f}",
                "recall": "{:.4f}",
                "f1-score": "{:.4f}"
            }),
            use_container_width=True
        )

        st.markdown("### 💡 Memahami Metrik Evaluasi")

        with st.expander("Apa arti setiap metrik?"):

            st.markdown("""
            **1. Precision (Ketepatan Prediksi)**

            Mengukur seberapa tepat prediksi model ketika
            menyatakan suatu gambar termasuk ke kelas tertentu.

            **2. Recall (Keberhasilan Mendeteksi)**

            Mengukur seberapa banyak gambar dari suatu kelas
            yang berhasil ditemukan oleh model.

            **3. F1-score (Skor Keseimbangan)**

            Gabungan antara precision dan recall untuk melihat
            keseimbangan keduanya.

            **4. Support (Jumlah Gambar)**

            Jumlah gambar sebenarnya yang terdapat pada setiap kelas
            di dataset test.

            **5. Accuracy (Akurasi)**

            Persentase seluruh gambar test yang berhasil
            diklasifikasikan dengan benar.

            **6. Macro Average**

            Rata-rata nilai setiap kelas dengan bobot yang sama.
            """)

        st.markdown("---")
        st.markdown("### 🧩 Tabel Perbandingan Prediksi (Confusion Matrix)")

        st.write(
            "Pilih model untuk melihat jumlah gambar yang "
            "diprediksi benar dan salah pada setiap kelas."
        )

        matrix_model = st.selectbox(
            "Pilih model evaluasi",
            ["MobileNetV2", "CNN"],
            key="matrix_model"
        )

        selected_result = results[matrix_model]

        matrix = np.array(
            selected_result["matrix"]
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        fig, ax = plt.subplots(
            figsize=(12, 9)
        )

        sns.heatmap(
            matrix_df,
            annot=True,
            fmt="d",
            cmap="YlGn",
            linewidths=0.5,
            linecolor="white",
            xticklabels=[
                name.replace("_", " ")
                for name in CLASS_NAMES
            ],
            yticklabels=[
                name.replace("_", " ")
                for name in CLASS_NAMES
            ],
            ax=ax
        )

        ax.set_title(
            f"Confusion Matrix - {matrix_model}",
            fontsize=15,
            pad=15
        )

        ax.set_xlabel(
            "Prediksi Model",
            fontsize=11
        )

        ax.set_ylabel(
            "Label Sebenarnya",
            fontsize=11
        )

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.yticks(rotation=0)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Baris menunjukkan label sebenarnya, sedangkan kolom "
            "menunjukkan hasil prediksi model. Angka pada diagonal "
            "menunjukkan jumlah prediksi yang benar."
        )

        with st.expander("Cara membaca Confusion Matrix"):

            st.markdown("""
            - **Diagonal utama:** jumlah gambar yang berhasil
              diklasifikasikan dengan benar.
            - **Di luar diagonal:** jumlah gambar yang salah
              diklasifikasikan ke kelas lain.
            - **Warna lebih gelap:** menunjukkan jumlah gambar
              yang lebih banyak pada sel tersebut.

            Contohnya, jika baris Anthracnose dan kolom Anthracnose
            menunjukkan angka 119, berarti ada 119 gambar
            Anthracnose yang berhasil dikenali dengan benar.
            """)

    else:

        st.info(
            "Klik tombol Evaluasi Kedua Model untuk melihat "
            "hasil perbandingan dan confusion matrix."
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <div style="font-size:22px;margin-bottom:8px;">🌿</div>
    <b style="color:#496b50;">LeafCare AI</b>
    <br>
    Growing healthier mango plants with Artificial Intelligence.
    <br><br>
    <span>Educational Project · Deep Learning · Mango Leaf Classification</span>
    <br>
    <span>
        Hasil prediksi merupakan alat bantu edukasi,
        bukan pengganti diagnosis ahli pertanian.
    </span>
</div>
""", unsafe_allow_html=True)
