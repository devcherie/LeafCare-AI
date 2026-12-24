# 🍃 LeafCare AI

### Sistem Deteksi Daun Mangga dan Klasifikasi Penyakit Menggunakan CNN dan MobileNetV2 Berbasis Website

**Deep Learning-Based Mango Leaf Detection and Disease Classification System**

- **Aplikasi:** https://leafcare-ai-devcherie.streamlit.app/
- **Repository:** https://github.com/devcherie/LeafCare-AI

---

## 1. Project Overview

**LeafCare AI** merupakan aplikasi berbasis website yang dikembangkan untuk mendeteksi gambar daun mangga dan mengidentifikasi penyakit atau kondisi sehat pada daun menggunakan teknologi Deep Learning.

Proyek ini mengimplementasikan dua arsitektur model, yaitu **Convolutional Neural Network (CNN)** dan **MobileNetV2**. Kedua model digunakan untuk membandingkan performa dalam proses deteksi daun mangga dan klasifikasi penyakit.

Sistem menerapkan pendekatan **Two-Stage Classification** melalui dua tahapan:

1. **Deteksi:** menentukan apakah gambar merupakan daun mangga atau bukan.
2. **Klasifikasi:** mengidentifikasi kondisi daun ke dalam delapan kategori apabila gambar terdeteksi sebagai daun mangga.

Aplikasi dikembangkan menggunakan Python, TensorFlow/Keras, dan Streamlit. Pengguna dapat mengunggah gambar, memilih model, melihat hasil prediksi, mengeksplorasi dataset, serta membandingkan hasil evaluasi model.

## 2. Latar Belakang dan Tujuan

Penyakit pada daun mangga dapat memengaruhi pertumbuhan dan kesehatan tanaman. Identifikasi secara manual membutuhkan ketelitian dalam mengamati karakteristik visual daun, terutama ketika gejala beberapa penyakit memiliki kemiripan.

Teknologi Deep Learning, khususnya pengolahan citra, dapat digunakan untuk mempelajari pola visual gambar dan membantu proses identifikasi. Oleh karena itu, LeafCare AI dikembangkan sebagai implementasi Deep Learning dalam bidang pertanian.

Tujuan proyek:

1. Mengembangkan aplikasi website untuk mendeteksi gambar daun mangga.
2. Mengklasifikasikan kondisi daun mangga ke dalam kategori penyakit dan sehat.
3. Mengimplementasikan CNN dan MobileNetV2 untuk pengolahan citra.
4. Menerapkan pendekatan Two-Stage Classification.
5. Membandingkan performa kedua model berdasarkan hasil evaluasi.
6. Menampilkan hasil prediksi dan confidence score melalui antarmuka website.

---

## 3. Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| TensorFlow / Keras | Pengembangan dan pelatihan model |
| CNN | Model klasifikasi citra |
| MobileNetV2 | Model berbasis Transfer Learning |
| Streamlit | Pengembangan aplikasi website |
| NumPy | Pengolahan data numerik |
| Pandas | Pengolahan data dan hasil evaluasi |
| Matplotlib / Seaborn | Visualisasi hasil |
| Scikit-learn | Evaluasi performa model |
| Pillow | Pemrosesan gambar |

## 4. Fitur Aplikasi

### 4.1 Scanner

Digunakan untuk melakukan deteksi dan klasifikasi gambar daun.

- Mengunggah gambar.
- Memilih model CNN atau MobileNetV2.
- Mendeteksi apakah gambar merupakan daun mangga.
- Mengklasifikasikan penyakit jika gambar terdeteksi sebagai daun mangga.
- Menampilkan hasil prediksi dan confidence score.
- Menampilkan distribusi probabilitas prediksi.

### 4.2 Dataset Explorer

Digunakan untuk mengeksplorasi dataset yang digunakan dalam pengembangan model.

- Melihat informasi dataset.
- Melihat kategori kelas.
- Melihat contoh gambar.
- Mengeksplorasi gambar berdasarkan kategori.

### 4.3 Model Evaluation

Digunakan untuk membandingkan performa model CNN dan MobileNetV2 pada klasifikasi delapan kategori. Informasi yang ditampilkan meliputi Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix.

---

## 5. Metodologi Sistem

LeafCare AI menerapkan pendekatan **Two-Stage Classification**.

### 5.1 Tahap Pertama: Deteksi Daun Mangga

Tahap pertama menentukan apakah gambar termasuk daun mangga atau bukan.

| Label | Keterangan |
|---|---|
| `Mango_Leaf` | Gambar daun mangga |
| `Not_Mango_Leaf` | Gambar selain daun mangga |

Model yang digunakan adalah CNN dan MobileNetV2. Jika gambar terdeteksi sebagai `Not_Mango_Leaf`, proses dihentikan. Jika gambar terdeteksi sebagai `Mango_Leaf`, proses dilanjutkan ke tahap klasifikasi.

### 5.2 Tahap Kedua: Klasifikasi Penyakit

Tahap kedua mengidentifikasi kondisi daun mangga ke dalam delapan kategori.

| No. | Kelas | Keterangan |
|---:|---|---|
| 1 | Anthracnose | Penyakit antraknosa |
| 2 | Bacterial Canker | Penyakit kanker bakteri |
| 3 | Cutting Weevil | Kerusakan akibat kumbang pemotong |
| 4 | Die Back | Gejala mati pucuk |
| 5 | Gall Midge | Kerusakan akibat lalat puru |
| 6 | Healthy | Daun sehat |
| 7 | Powdery Mildew | Penyakit embun tepung |
| 8 | Sooty Mould | Penyakit jamur jelaga |

### 5.3 Alur Sistem

```text
             INPUT GAMBAR
                   |
                   v
              PREPROCESSING
                   |
                   v
          DETEKSI DAUN MANGGA
                   |
             +-----+-----+
             |           |
             v           v
        MANGO LEAF   NOT MANGO LEAF
             |           |
             v           v
       KLASIFIKASI      HASIL:
         PENYAKIT    BUKAN DAUN
             |         MANGGA
             v
        8 KATEGORI
             |
             v
        HASIL PREDIKSI
             |
             v
       CONFIDENCE SCORE
```

---

## 6. Dataset dan Preprocessing

### 6.1 Dataset Klasifikasi Penyakit

Dataset utama yang digunakan adalah **Mango Leaf Disease Dataset (MLD24)** dengan delapan kategori dan total 6.400 gambar.

| Kategori | Jumlah |
|---|---:|
| Anthracnose | 800 |
| Bacterial Canker | 800 |
| Cutting Weevil | 800 |
| Die Back | 800 |
| Gall Midge | 800 |
| Healthy | 800 |
| Powdery Mildew | 800 |
| Sooty Mould | 800 |
| **Total** | **6.400** |

Sumber: [Mendeley Data – MLD24](https://data.mendeley.com/datasets/6dvpywm2m2/1)  
DOI: `10.17632/6dvpywm2m2.1`  
Lisensi: CC BY 4.0.

### 6.2 Dataset Deteksi Daun Mangga

Dataset deteksi menggunakan dua kategori, yaitu `Mango_Leaf` dan `Not_Mango_Leaf`.

| Sumber | Penggunaan |
|---|---|
| MLD24 | Gambar daun mangga |
| Mango Pest | Data tambahan daun mangga |
| PlantDoc | Gambar daun tanaman selain mangga |
| CIFAR-10 | Gambar objek selain daun mangga |

Sumber dataset tambahan:

- [Mango Pest – Hugging Face](https://huggingface.co/datasets/Project-AgML/mango_pest_original_classification)
- [PlantDoc – Hugging Face](https://huggingface.co/datasets/Project-AgML/plant_doc_classification)
- [CIFAR-10 – University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html)

### 6.3 Hasil Dataset Deteksi

Setelah proses pemeriksaan dan pembersihan duplikasi gambar, diperoleh 7.602 gambar.

| Pembagian | Mango_Leaf | Not_Mango_Leaf | Total |
|---|---:|---:|---:|
| Train | 4.783 | 559 | 5.342 |
| Validation | 1.018 | 120 | 1.138 |
| Test | 1.002 | 120 | 1.122 |
| **Total** | **6.803** | **799** | **7.602** |

### 6.4 Pembagian Dataset MLD24

Dataset klasifikasi dibagi menggunakan metode stratified split.

| Pembagian | Persentase | Jumlah |
|---|---:|---:|
| Training | 70% | 4.480 |
| Validation | 15% | 960 |
| Testing | 15% | 960 |
| **Total** | **100%** | **6.400** |

Pembagian data menggunakan random seed 42.

### 6.5 Preprocessing dan Augmentation

Gambar diproses sebelum dimasukkan ke model melalui tahapan:

- Mengubah gambar ke format RGB.
- Mengubah ukuran menjadi 224 × 224 piksel.
- Mengubah gambar menjadi array numerik.
- Melakukan normalisasi sesuai arsitektur model.
- Mengelompokkan gambar berdasarkan label kelas.

Perbedaan normalisasi:

| Model | Preprocessing |
|---|---|
| CNN | Nilai piksel dibagi 255 (rentang 0–1) |
| MobileNetV2 | Menggunakan `preprocess_input` (rentang -1 sampai 1) |

Data augmentation diterapkan pada training set menggunakan Random Horizontal Flip, Random Rotation, dan Random Zoom. Data validation dan testing tidak menggunakan augmentasi acak.

---

## 7. Arsitektur Model

Dua arsitektur yang digunakan dalam proyek ini adalah CNN dan MobileNetV2.

### 7.1 Convolutional Neural Network (CNN)

CNN merupakan arsitektur Deep Learning yang digunakan untuk mempelajari karakteristik visual gambar melalui lapisan convolution dan pooling.

Arsitektur CNN deteksi menggunakan:

1. Input 224 × 224 × 3.
2. Data augmentation.
3. Convolutional Layer dengan 32 filter.
4. Max Pooling.
5. Convolutional Layer dengan 64 filter.
6. Max Pooling.
7. Convolutional Layer dengan 128 filter.
8. Max Pooling.
9. Global Average Pooling.
10. Dense Layer 128 neuron dengan aktivasi ReLU.
11. Dropout 0,5.
12. Output Layer 2 neuron dengan aktivasi Softmax.

Model CNN deteksi memiliki sekitar 110.018 parameter yang dapat dilatih.

### 7.2 MobileNetV2

MobileNetV2 merupakan arsitektur Deep Learning yang dirancang untuk efisiensi komputasi. Model ini menggunakan pendekatan Transfer Learning dengan bobot awal dari ImageNet.

Arsitektur MobileNetV2 deteksi menggunakan:

1. Input 224 × 224 × 3.
2. Data augmentation.
3. MobileNetV2 sebagai feature extractor.
4. Backbone dibekukan selama training.
5. Global Average Pooling.
6. Dropout 0,3.
7. Dense Layer 2 neuron dengan aktivasi Softmax.

Jumlah parameter model deteksi:

| Parameter | Jumlah |
|---|---:|
| Total Parameters | 2.260.546 |
| Trainable Parameters | 2.562 |
| Non-trainable Parameters | 2.257.984 |

Pada tahap klasifikasi, kedua arsitektur menggunakan model yang telah dilatih untuk mengenali delapan kategori MLD24.

### 7.3 Perbandingan Arsitektur

| Aspek | CNN | MobileNetV2 |
|---|---|---|
| Pendekatan | Custom CNN | Transfer Learning |
| Bobot awal | Dilatih dari awal | ImageNet |
| Feature extraction | Convolutional layers | MobileNetV2 backbone |
| Ukuran input | 224 × 224 × 3 | 224 × 224 × 3 |
| Output deteksi | 2 kelas | 2 kelas |
| Output klasifikasi | 8 kelas | 8 kelas |

---

## 8. Proses Training dan Penyimpanan Model

Training dilakukan secara terpisah untuk tahap deteksi dan klasifikasi penyakit.

### 8.1 Konfigurasi Training

| Konfigurasi | Deteksi | Klasifikasi |
|---|---:|---:|
| Image Size | 224 × 224 | 224 × 224 |
| Batch Size | 32 | 32 |
| Maksimum Epoch | 20 | 10 |
| Jumlah Kelas | 2 | 8 |

CNN deteksi dilatih selama 20 epoch dengan checkpoint untuk menyimpan model berdasarkan validation loss terbaik.

MobileNetV2 deteksi menggunakan EarlyStopping dengan patience 5. Model terbaik diperoleh pada epoch ke-16 dan bobot terbaik dipulihkan setelah training.

Model klasifikasi CNN dan MobileNetV2 dilatih secara terpisah menggunakan dataset MLD24.

### 8.2 File Model

Model hasil training disimpan dalam format `.keras`.

| Tahap | Model | Lokasi File |
|---|---|---|
| Deteksi | CNN | `models/detection_cnn_v2_best.keras` |
| Deteksi | MobileNetV2 | `models/detection_mobilenet_v2_best.keras` |
| Klasifikasi | CNN | `models/legacy_8class/cnn_best.keras` |
| Klasifikasi | MobileNetV2 | `models/legacy_8class/mobilenet_best.keras` |

Hasil monitoring training disimpan pada direktori `results/training_plots/`.

---

## 9. Hasil Evaluasi Model

Evaluasi dilakukan menggunakan data testing yang tidak digunakan selama proses training. Metrik yang digunakan meliputi Accuracy, Macro Precision, Macro Recall, dan Macro F1-Score.

### 9.1 Evaluasi Deteksi Daun Mangga

Pengujian dilakukan menggunakan 1.122 gambar testing:

- Mango_Leaf: 1.002 gambar.
- Not_Mango_Leaf: 120 gambar.

| Metrik | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 95,72% | 99,29% |
| Macro Precision | 89,22% | 99,21% |
| Macro Recall | 88,07% | 97,03% |
| Macro F1-Score | 88,64% | 98,09% |
| Prediksi Benar | 1.074 | 1.114 |
| Prediksi Salah | 48 | 8 |

### 9.2 Confusion Matrix Deteksi

Baris menunjukkan label sebenarnya, sedangkan kolom menunjukkan hasil prediksi model.

**CNN**

| Actual / Predicted | Mango_Leaf | Not_Mango_Leaf |
|---|---:|---:|
| Mango_Leaf | 980 | 22 |
| Not_Mango_Leaf | 26 | 94 |

**MobileNetV2**

| Actual / Predicted | Mango_Leaf | Not_Mango_Leaf |
|---|---:|---:|
| Mango_Leaf | 1.001 | 1 |
| Not_Mango_Leaf | 7 | 113 |

### 9.3 Evaluasi Klasifikasi Penyakit

Pengujian dilakukan menggunakan 960 gambar testing MLD24, dengan 120 gambar untuk setiap kelas.

| Metrik | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 87,71% | 98,12% |
| Macro Precision | 88,18% | 98,15% |
| Macro Recall | 87,71% | 98,12% |
| Macro F1-Score | 87,77% | 98,12% |
| Prediksi Benar | 842 | 942 |
| Prediksi Salah | 118 | 18 |

### 9.4 Confusion Matrix Klasifikasi Penyakit

Urutan kelas: Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, dan Sooty Mould.

**CNN**

| Actual / Predicted | Anth. | Bact. | Cut. | Die. | Gall | Healthy | Powdery | Sooty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Anthracnose | 115 | 1 | 1 | 3 | 0 | 0 | 0 | 0 |
| Bacterial Canker | 0 | 100 | 0 | 1 | 0 | 1 | 9 | 9 |
| Cutting Weevil | 2 | 9 | 93 | 0 | 16 | 0 | 0 | 0 |
| Die Back | 0 | 0 | 0 | 120 | 0 | 0 | 0 | 0 |
| Gall Midge | 0 | 2 | 5 | 0 | 90 | 0 | 8 | 15 |
| Healthy | 0 | 2 | 0 | 0 | 7 | 111 | 0 | 0 |
| Powdery Mildew | 0 | 1 | 0 | 0 | 6 | 0 | 109 | 4 |
| Sooty Mould | 0 | 4 | 0 | 0 | 5 | 0 | 7 | 104 |

**MobileNetV2**

| Actual / Predicted | Anth. | Bact. | Cut. | Die. | Gall | Healthy | Powdery | Sooty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Anthracnose | 118 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| Bacterial Canker | 0 | 118 | 0 | 0 | 0 | 1 | 0 | 1 |
| Cutting Weevil | 0 | 0 | 120 | 0 | 0 | 0 | 0 | 0 |
| Die Back | 0 | 0 | 0 | 120 | 0 | 0 | 0 | 0 |
| Gall Midge | 0 | 0 | 0 | 0 | 118 | 0 | 1 | 1 |
| Healthy | 0 | 0 | 0 | 1 | 0 | 119 | 0 | 0 |
| Powdery Mildew | 0 | 0 | 0 | 0 | 3 | 3 | 113 | 1 |
| Sooty Mould | 0 | 0 | 0 | 0 | 3 | 0 | 1 | 116 |

Keterangan singkatan: Anth. = Anthracnose, Bact. = Bacterial Canker, Cut. = Cutting Weevil, Die. = Die Back, Gall = Gall Midge, Powdery = Powdery Mildew, dan Sooty = Sooty Mould.

### 9.5 Analisis Hasil

Berdasarkan hasil pengujian, MobileNetV2 memperoleh performa lebih tinggi dibandingkan CNN pada kedua tahap.

- **Deteksi:** MobileNetV2 memperoleh accuracy 99,29%, sedangkan CNN memperoleh 95,72%.
- **Klasifikasi:** MobileNetV2 memperoleh accuracy 98,12%, sedangkan CNN memperoleh 87,71%.

Hasil ini menunjukkan bahwa MobileNetV2 memberikan performa lebih baik pada dataset pengujian yang digunakan. Penggunaan bobot pretrained ImageNet menjadi salah satu faktor yang dapat mendukung kemampuan ekstraksi fitur model.

> **Catatan:** Evaluasi pada menu Model Evaluation aplikasi berfokus pada klasifikasi delapan kelas menggunakan 960 gambar testing MLD24. Hasil evaluasi deteksi dua kelas dilaporkan secara terpisah. Nilai accuracy kedua tahap tidak dijumlahkan atau digabungkan menjadi satu nilai accuracy sistem.

---

## 10. Struktur Direktori Proyek

```text
LeafCare-AI/
│
├── app.py
├── preprocessing.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── split/
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/
│   ├── detection_cnn_v2_best.keras
│   ├── detection_mobilenet_v2_best.keras
│   │
│   └── legacy_8class/
│       ├── cnn_best.keras
│       └── mobilenet_best.keras
│
├── results/
│   ├── final_8class/
│   ├── legacy_8class/
│   └── training_plots/
│
└── scripts/
    └── Script training, evaluasi, dan pengolahan dataset
```

| File / Folder | Fungsi |
|---|---|
| `app.py` | Menjalankan aplikasi Streamlit |
| `preprocessing.py` | Memuat dan mempersiapkan dataset |
| `requirements.txt` | Daftar dependensi proyek |
| `dataset/` | Menyimpan dataset gambar |
| `models/` | Menyimpan model Deep Learning |
| `results/` | Menyimpan hasil eksperimen dan evaluasi |
| `scripts/` | Menyimpan script training, evaluasi, dan pengolahan dataset |
| `.gitignore` | Mengatur file yang tidak disertakan dalam Git |

---

## 11. Instalasi dan Menjalankan Aplikasi

### 11.1 Clone Repository

```bash
git clone https://github.com/devcherie/LeafCare-AI.git
cd LeafCare-AI
```

### 11.2 Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan pada Windows:

```bash
.venv\Scripts\activate
```

Aktifkan pada Linux atau macOS:

```bash
source .venv/bin/activate
```

### 11.3 Instalasi Dependensi

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 11.4 Menjalankan Aplikasi

Pastikan dataset dan file model tersedia sesuai struktur direktori proyek, kemudian jalankan:

```bash
streamlit run app.py
```

Aplikasi dapat dibuka melalui alamat lokal yang ditampilkan pada terminal.

---

## 12. Deployment

LeafCare AI dipublikasikan menggunakan **Streamlit Community Cloud**.

- **Aplikasi:** https://leafcare-ai-devcherie.streamlit.app/
- **Streamlit Community Cloud:** https://share.streamlit.io/
- **Repository:** https://github.com/devcherie/LeafCare-AI

---

## 13. Keterbatasan Sistem

1. Hasil prediksi dapat dipengaruhi oleh pencahayaan, resolusi, sudut pengambilan gambar, dan kualitas gambar.
2. Variasi gambar pada dataset belum tentu mencakup seluruh kondisi daun di lapangan.
3. Dataset deteksi memiliki jumlah gambar Mango_Leaf dan Not_Mango_Leaf yang berbeda.
4. Pengujian pada dataset belum menjamin performa yang sama pada seluruh kondisi dunia nyata.
5. Hasil prediksi merupakan informasi awal dan bukan pengganti diagnosis ahli pertanian.

---

## 14. Kesimpulan

LeafCare AI berhasil dikembangkan sebagai aplikasi berbasis website untuk mendeteksi daun mangga dan mengklasifikasikan penyakitnya menggunakan pendekatan Two-Stage Classification.

Dua arsitektur yang diimplementasikan adalah CNN dan MobileNetV2. Berdasarkan hasil evaluasi, MobileNetV2 memperoleh accuracy sebesar 99,29% pada tahap deteksi dan 98,12% pada tahap klasifikasi penyakit.

Hasil tersebut menunjukkan bahwa MobileNetV2 memberikan performa lebih baik dibandingkan CNN pada dataset pengujian yang digunakan.

Proyek ini menjadi salah satu implementasi teknologi Deep Learning dalam bidang pertanian, khususnya untuk membantu proses identifikasi penyakit daun mangga melalui citra digital.

---

## 15. Referensi

### Dataset

1. [Mango Leaf Disease Dataset (MLD24) – Mendeley Data](https://data.mendeley.com/datasets/6dvpywm2m2/1)
2. [Mango Pest Dataset – Hugging Face](https://huggingface.co/datasets/Project-AgML/mango_pest_original_classification)
3. [PlantDoc Dataset – Hugging Face](https://huggingface.co/datasets/Project-AgML/plant_doc_classification)
4. [CIFAR-10 – University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html)

### Teknologi

- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [Streamlit](https://streamlit.io/)
- [MobileNetV2 Research Paper](https://arxiv.org/abs/1801.04381)
- [Scikit-learn](https://scikit-learn.org/)

---

## 16. Pengembang

**LeafCare AI** dikembangkan sebagai proyek Ujian Akhir Praktikum (UAP) mata kuliah Pembelajaran Mesin.

| Informasi | Keterangan |
|---|---|
| Nama Proyek | LeafCare AI |
| Bidang | Deep Learning dan Image Classification |
| Tema | FARM |
| Bahasa Pemrograman | Python |
| Framework Deep Learning | TensorFlow / Keras |
| Framework Website | Streamlit |
| GitHub Repository | [devcherie/LeafCare-AI](https://github.com/devcherie/LeafCare-AI) |

---

<p align="center">
  <b>🍃 LeafCare AI</b><br>
  Deep Learning for Mango Leaf Detection and Disease Classification
</p>
