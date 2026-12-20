# 🍃 LeafCare AI

### Sistem Deteksi Daun Mangga dan Klasifikasi Penyakit Menggunakan Convolutional Neural Network (CNN) dan MobileNetV2 Berbasis Website

## 🌐 Live Demo

Aplikasi LeafCare AI dapat diakses secara online melalui Streamlit Community Cloud.

**Link Aplikasi:** https://leafcare-ai-devcherie.streamlit.app/
<p align="center">
  <b>Deep Learning-Based Mango Leaf Detection and Disease Classification System</b>
</p>

---

## 1. Project Overview

**LeafCare AI** merupakan sistem berbasis website yang dikembangkan untuk mendeteksi apakah sebuah gambar merupakan daun mangga serta mengidentifikasi penyakit atau kondisi sehat pada daun mangga menggunakan teknologi Deep Learning.

Sistem ini mengimplementasikan dua arsitektur Deep Learning, yaitu **Convolutional Neural Network (CNN)** dan **MobileNetV2**. Kedua model digunakan untuk membandingkan performa dalam proses deteksi daun mangga dan klasifikasi penyakit.

LeafCare AI menggunakan pendekatan klasifikasi dua tahap (*two-stage classification*) agar sistem dapat memeriksa objek terlebih dahulu sebelum melakukan identifikasi penyakit.

Aplikasi dikembangkan menggunakan Python, TensorFlow/Keras, dan Streamlit sehingga pengguna dapat melakukan pengujian gambar melalui antarmuka website tanpa harus menjalankan kode pemrograman secara langsung.

## 2. Latar Belakang

Tanaman mangga merupakan salah satu tanaman hortikultura yang memiliki nilai ekonomi dan banyak dibudidayakan. Namun, pertumbuhan tanaman mangga dapat terganggu oleh berbagai penyakit yang menyerang bagian daun.

Identifikasi penyakit daun secara manual membutuhkan pengetahuan dan ketelitian dalam mengamati karakteristik visual daun. Kesalahan identifikasi dapat menyebabkan penanganan yang kurang tepat.

Perkembangan teknologi Deep Learning, khususnya pengolahan citra (*image classification*), memungkinkan komputer mempelajari pola visual dari gambar untuk melakukan proses pengenalan objek dan klasifikasi.

Berdasarkan permasalahan tersebut, dikembangkan LeafCare AI sebagai sistem pendeteksian dan klasifikasi penyakit daun mangga menggunakan dua pendekatan model, yaitu CNN dan MobileNetV2.

## 3. Tujuan Proyek

Pengembangan LeafCare AI memiliki beberapa tujuan:

1. Mengembangkan sistem berbasis website untuk mendeteksi gambar daun mangga.
2. Mengklasifikasikan kondisi daun mangga ke dalam kategori penyakit dan sehat.
3. Mengimplementasikan model CNN dan MobileNetV2 dalam pengolahan citra.
4. Membandingkan performa kedua model berdasarkan hasil evaluasi.
5. Menampilkan hasil prediksi beserta tingkat kepercayaan model melalui antarmuka yang mudah digunakan.
6. Menerapkan teknologi Deep Learning dalam permasalahan pertanian, khususnya identifikasi penyakit daun mangga.

## 4. Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| TensorFlow | Framework Deep Learning |
| Keras | Pembuatan dan pelatihan model |
| CNN | Model klasifikasi citra |
| MobileNetV2 | Model transfer learning |
| Streamlit | Pengembangan aplikasi website |
| NumPy | Pengolahan array dan data numerik |
| Pandas | Pengolahan data dan hasil evaluasi |
| Matplotlib | Visualisasi grafik training |
| Seaborn | Visualisasi confusion matrix |
| Scikit-learn | Evaluasi performa model |
| Pillow | Pemrosesan gambar |

---

## 5. Fitur Aplikasi

LeafCare AI memiliki tiga menu utama yang dapat digunakan oleh pengguna.

### 5.1 Scanner

Menu Scanner digunakan untuk melakukan deteksi dan klasifikasi gambar daun.

Fitur yang tersedia:
- Mengunggah gambar melalui format gambar yang didukung aplikasi.
- Memilih model CNN atau MobileNetV2.
- Mendeteksi apakah gambar termasuk daun mangga atau bukan.
- Mengklasifikasikan penyakit jika gambar terdeteksi sebagai daun mangga.
- Menampilkan hasil prediksi.
- Menampilkan confidence score atau tingkat kepercayaan prediksi.
- Menampilkan distribusi probabilitas prediksi kelas.

### 5.2 Dataset Explorer

Menu Dataset Explorer digunakan untuk melihat dan mengeksplorasi dataset yang digunakan dalam pengembangan model.

Fitur yang tersedia:
- Melihat informasi dataset.
- Melihat kategori kelas.
- Melihat contoh gambar.
- Mengeksplorasi data gambar berdasarkan kategori.

### 5.3 Model Evaluation

Menu Model Evaluation digunakan untuk membandingkan performa model CNN dan MobileNetV2.

Informasi evaluasi meliputi:
- Accuracy.
- Precision.
- Recall.
- F1-Score.
- Confusion Matrix.
- Perbandingan performa model.

## 6. Metodologi Sistem

LeafCare AI menerapkan pendekatan **Two-Stage Classification**, yaitu proses klasifikasi yang dilakukan melalui dua tahapan.

Pendekatan ini digunakan agar sistem tidak langsung mengklasifikasikan semua gambar ke dalam kategori penyakit daun mangga.

### 6.1 Alur Sistem

Proses kerja sistem:

1. Pengguna mengunggah gambar.
2. Gambar melalui tahap preprocessing.
3. Model deteksi menentukan apakah gambar merupakan daun mangga.
4. Jika gambar bukan daun mangga, sistem menampilkan hasil Not Mango Leaf.
5. Jika gambar merupakan daun mangga, gambar diteruskan ke model klasifikasi penyakit.
6. Model mengidentifikasi salah satu dari delapan kategori.
7. Sistem menampilkan hasil prediksi dan confidence score.

### 6.2 Tahap Pertama: Deteksi Daun Mangga

Tahap pertama bertujuan membedakan gambar daun mangga dengan gambar selain daun mangga.

Tahap ini menggunakan klasifikasi biner (*binary classification*) dengan dua kelas:

| Label | Keterangan |
|---|---|
| Mango_Leaf | Gambar daun mangga |
| Not_Mango_Leaf | Gambar selain daun mangga |

Dua model yang digunakan:
- CNN
- MobileNetV2

Jika hasil deteksi menunjukkan Not_Mango_Leaf, proses dihentikan dan sistem tidak melanjutkan klasifikasi penyakit.

### 6.3 Tahap Kedua: Klasifikasi Penyakit Daun Mangga

Tahap kedua hanya dijalankan apabila gambar berhasil terdeteksi sebagai daun mangga.

Tahap ini menggunakan klasifikasi multikelas (*multiclass classification*) dengan delapan kategori:

| No. | Kelas | Keterangan |
|---:|---|---|
| 1 | Anthracnose | Penyakit antraknosa |
| 2 | Bacterial Canker | Penyakit kanker bakteri |
| 3 | Cutting Weevil | Kerusakan akibat kumbang pemotong |
| 4 | Die Back | Gejala mati pucuk atau cabang |
| 5 | Gall Midge | Kerusakan akibat lalat puru |
| 6 | Healthy | Daun dalam kondisi sehat |
| 7 | Powdery Mildew | Penyakit embun tepung |
| 8 | Sooty Mould | Penyakit jamur jelaga |

Dua model yang digunakan:
- CNN
- MobileNetV2

### 6.4 Diagram Alur Klasifikasi

```text
              INPUT GAMBAR
                    |
                    v
               PREPROCESSING
                    |
                    v
          DETEKSI DAUN MANGGA
                    |
             +------+------+
             |             |
             v             v
        MANGO LEAF     NOT MANGO LEAF
             |             |
             v             v
      KLASIFIKASI       HASIL:
        PENYAKIT       BUKAN DAUN
             |          MANGGA
             v
       8 KATEGORI
             |
             v
       HASIL PREDIKSI
             |
             v
       CONFIDENCE SCORE

```


## 7. Dataset

LeafCare AI menggunakan dataset gambar daun mangga dan gambar pembanding untuk membangun dua tahap klasifikasi.

Dataset dibagi berdasarkan kebutuhan masing-masing tahap, yaitu dataset klasifikasi penyakit dan dataset deteksi daun mangga.

### 7.1 Dataset Klasifikasi Penyakit Daun Mangga

Dataset utama yang digunakan adalah **Mango Leaf Disease Dataset (MLD24)**.

Dataset ini terdiri dari 8 kategori dengan total 6.400 gambar. Setiap kategori memiliki 800 gambar.

| No. | Kategori | Jumlah Gambar |
|---:|---|---:|
| 1 | Anthracnose | 800 |
| 2 | Bacterial Canker | 800 |
| 3 | Cutting Weevil | 800 |
| 4 | Die Back | 800 |
| 5 | Gall Midge | 800 |
| 6 | Healthy | 800 |
| 7 | Powdery Mildew | 800 |
| 8 | Sooty Mould | 800 |
| | **Total** | **6.400** |

Dataset digunakan untuk melatih dan mengevaluasi model klasifikasi penyakit daun mangga pada tahap kedua.

Sumber dataset:
- Mendeley Data: https://data.mendeley.com/datasets/6dvpywm2m2/1
- DOI: `10.17632/6dvpywm2m2.1`
- Lisensi: CC BY 4.0

### 7.2 Dataset Deteksi Daun Mangga

Tahap deteksi membutuhkan dua kategori, yaitu Mango_Leaf dan Not_Mango_Leaf.

Untuk membangun dataset tersebut, digunakan beberapa sumber data:

**A. Gambar daun mangga**

- Dataset MLD24 sebagai sumber gambar daun mangga.
- Dataset Mango Pest dari Hugging Face sebagai data tambahan gambar daun mangga.

Sumber tambahan:
https://huggingface.co/datasets/Project-AgML/mango_pest_original_classification

Dataset Mango Pest menyediakan 510 gambar yang digunakan sebagai tambahan data kelas Mango_Leaf.

**B. Gambar selain daun mangga**

Data kelas Not_Mango_Leaf dikumpulkan dari dua sumber:

- PlantDoc: gambar daun dari berbagai jenis tanaman selain mangga.
- CIFAR-10: gambar objek umum sebagai contoh gambar yang bukan daun mangga.

Sumber:
- PlantDoc: https://huggingface.co/datasets/Project-AgML/plant_doc_classification
- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html

Data tersebut digunakan untuk membantu model membedakan daun mangga dengan gambar lain.

### 7.3 Hasil Dataset Deteksi Setelah Pembersihan

Sebelum digunakan untuk training, dilakukan pemeriksaan duplikasi gambar berdasarkan nilai hash gambar.

Gambar duplikat dihapus agar satu gambar yang sama tidak muncul berulang kali pada dataset.

Hasil dataset setelah proses pembersihan:

| Pembagian | Mango_Leaf | Not_Mango_Leaf | Total |
|---|---:|---:|---:|
| Train | 4.783 | 559 | 5.342 |
| Validation | 1.018 | 120 | 1.138 |
| Test | 1.002 | 120 | 1.122 |
| **Total** | **6.803** | **799** | **7.602** |

Total dataset deteksi setelah pembersihan adalah **7.602 gambar**.

Pemeriksaan hash menghasilkan 7.602 gambar unik tanpa duplikasi identik antarsplit. Pemeriksaan ini membantu mengurangi risiko kebocoran data akibat gambar yang sama muncul pada beberapa bagian dataset.

### 7.4 Pembagian Dataset

Dataset klasifikasi penyakit MLD24 dibagi menggunakan metode stratified split dengan komposisi:

| Pembagian | Persentase | Jumlah |
|---|---:|---:|
| Training | 70% | 4.480 |
| Validation | 15% | 960 |
| Testing | 15% | 960 |
| **Total** | **100%** | **6.400** |

Setiap kelas memiliki jumlah data yang seimbang pada masing-masing pembagian.

Dataset deteksi juga dibagi menjadi training, validation, dan testing. Pembagian tersebut dipertahankan setelah proses pembersihan duplikasi.

- **Training set:** digunakan untuk melatih model.
- **Validation set:** digunakan untuk memantau performa model selama pelatihan.
- **Testing set:** digunakan untuk mengevaluasi performa model pada data yang tidak digunakan dalam training.

Pembagian data menggunakan random seed 42 agar proses pembagian dapat direproduksi.

### 7.5 Preprocessing Data

Sebelum dimasukkan ke model, gambar melalui beberapa tahap preprocessing.

Tahapan preprocessing meliputi:

1. Membaca gambar dari direktori dataset.
2. Memastikan gambar dapat dibaca.
3. Mengubah gambar menjadi format RGB.
4. Mengubah ukuran gambar menjadi 224 × 224 piksel.
5. Mengubah gambar menjadi array numerik.
6. Melakukan normalisasi sesuai kebutuhan arsitektur model.
7. Mengelompokkan gambar berdasarkan label kelas.

Perbedaan preprocessing untuk masing-masing model:

| Model | Preprocessing |
|---|---|
| CNN | Nilai piksel dibagi 255 sehingga berada pada rentang 0 sampai 1 |
| MobileNetV2 | Menggunakan `preprocess_input` dengan rentang nilai -1 sampai 1 |

Ukuran input yang digunakan oleh kedua model adalah:

`224 × 224 × 3`

Artinya, gambar memiliki tinggi 224 piksel, lebar 224 piksel, dan 3 kanal warna RGB.

### 7.6 Data Augmentation

Data augmentation digunakan untuk menambah variasi gambar selama proses training.

Teknik augmentasi yang diterapkan meliputi:

- Random Horizontal Flip
- Random Rotation
- Random Zoom

Augmentasi diterapkan pada data training untuk membantu model mempelajari variasi visual gambar.

Data validation dan testing tidak menggunakan augmentasi acak sehingga evaluasi dilakukan menggunakan gambar yang tidak mengalami perubahan augmentasi.

---

## 8. Arsitektur Model Deep Learning

LeafCare AI menggunakan dua arsitektur utama, yaitu Convolutional Neural Network (CNN) dan MobileNetV2.

Kedua arsitektur diterapkan pada tahap deteksi daun mangga maupun tahap klasifikasi penyakit.

### 8.1 Convolutional Neural Network (CNN)

CNN merupakan arsitektur Deep Learning yang dirancang untuk memproses data berbentuk grid, seperti gambar.

CNN mempelajari pola visual melalui beberapa lapisan sehingga dapat mengenali karakteristik gambar, seperti bentuk, tekstur, warna, dan pola tertentu.

Pada tahap deteksi daun mangga, arsitektur CNN menggunakan susunan berikut:

1. Input gambar berukuran 224 × 224 × 3.
2. Data augmentation.
3. Convolutional Layer dengan 32 filter.
4. Max Pooling.
5. Convolutional Layer dengan 64 filter.
6. Max Pooling.
7. Convolutional Layer dengan 128 filter.
8. Max Pooling.
9. Global Average Pooling.
10. Dense Layer dengan 128 neuron dan aktivasi ReLU.
11. Dropout sebesar 0,5.
12. Output Layer dengan 2 neuron dan aktivasi Softmax.

Model CNN deteksi memiliki sekitar 110.018 parameter yang dapat dilatih.

Pada tahap klasifikasi penyakit, CNN menggunakan model klasifikasi 8 kelas yang telah dilatih menggunakan dataset MLD24.

### 8.2 MobileNetV2

MobileNetV2 merupakan arsitektur Deep Learning yang dirancang agar efisien dalam penggunaan komputasi dan jumlah parameter.

Model ini menggunakan pendekatan *depthwise separable convolution* dan *inverted residual block* untuk mengurangi kompleksitas komputasi.

MobileNetV2 pada proyek ini menggunakan bobot awal dari ImageNet melalui pendekatan **Transfer Learning**.

Arsitektur MobileNetV2 untuk tahap deteksi menggunakan susunan berikut:

1. Input gambar berukuran 224 × 224 × 3.
2. Data augmentation.
3. MobileNetV2 sebagai feature extractor dengan `include_top=False`.
4. Backbone MobileNetV2 dibekukan (*frozen*) selama proses training.
5. Global Average Pooling.
6. Dropout sebesar 0,3.
7. Dense Layer dengan 2 neuron dan aktivasi Softmax.

Model deteksi MobileNetV2 memiliki:
- Total parameter: 2.260.546.
- Trainable parameters: 2.562.
- Non-trainable parameters: 2.257.984.

Pada tahap klasifikasi penyakit, digunakan model MobileNetV2 8 kelas yang telah dilatih menggunakan dataset MLD24.

### 8.3 Perbandingan Arsitektur

| Aspek | CNN | MobileNetV2 |
|---|---|---|
| Pendekatan | Custom CNN | Transfer Learning |
| Bobot awal | Dibangun dan dilatih dari awal | ImageNet |
| Feature extraction | Convolutional layers | MobileNetV2 backbone |
| Ukuran input | 224 × 224 × 3 | 224 × 224 × 3 |
| Output deteksi | 2 kelas | 2 kelas |
| Output klasifikasi | 8 kelas | 8 kelas |

## 9. Proses Training Model

Training dilakukan secara terpisah untuk tahap deteksi dan tahap klasifikasi penyakit.

### 9.1 Training Tahap Deteksi

Pada tahap ini, model dilatih untuk mengenali dua kategori gambar:

- Mango_Leaf
- Not_Mango_Leaf

Konfigurasi utama:
- Ukuran gambar: 224 × 224 piksel.
- Batch size: 32.
- Maksimum epoch: 20.
- Data augmentation diterapkan pada training set.

**CNN:**
- Dilatih selama 20 epoch.
- Menggunakan checkpoint untuk menyimpan model dengan validation loss terbaik.

**MobileNetV2:**
- Maksimum 20 epoch.
- Menggunakan EarlyStopping dengan patience 5.
- Model terbaik diperoleh pada epoch ke-16.
- Bobot terbaik dipulihkan setelah proses training selesai.

### 9.2 Training Tahap Klasifikasi Penyakit

Pada tahap ini, model dilatih menggunakan dataset MLD24 dengan delapan kategori penyakit dan kondisi sehat.

Konfigurasi utama:
- Ukuran gambar: 224 × 224 piksel.
- Batch size: 32.
- Jumlah kelas: 8.
- Jumlah epoch: 10.
- Data training, validation, dan testing mengikuti pembagian dataset MLD24.

Model CNN dan MobileNetV2 dilatih secara terpisah agar performanya dapat dibandingkan.

### 9.3 Penyimpanan Model

Model hasil training disimpan dalam format `.keras`.

File model yang digunakan oleh aplikasi:

| Tahap | Model | File |
|---|---|---|
| Deteksi | CNN | `models/detection_cnn_v2_best.keras` |
| Deteksi | MobileNetV2 | `models/detection_mobilenet_v2_best.keras` |
| Klasifikasi | CNN | `models/legacy_8class/cnn_best.keras` |
| Klasifikasi | MobileNetV2 | `models/legacy_8class/mobilenet_best.keras` |

Model terbaik digunakan oleh aplikasi agar proses prediksi menggunakan bobot hasil training yang telah dipilih berdasarkan proses validasi.

### 9.4 Monitoring Training

Selama proses training, performa model dipantau melalui:
- Training Accuracy.
- Validation Accuracy.
- Training Loss.
- Validation Loss.

Hasil training disimpan dalam file CSV dan digunakan untuk membuat grafik perkembangan model.

Grafik training tersedia pada direktori:

`results/training_plots/`

---

## 10. Hasil Evaluasi Model

Evaluasi dilakukan menggunakan data testing yang tidak digunakan selama proses training.

Pengujian dibagi menjadi dua bagian:
1. Evaluasi deteksi daun mangga.
2. Evaluasi klasifikasi penyakit daun mangga.

Metrik yang digunakan meliputi Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix.

### 10.1 Metrik Evaluasi

Beberapa metrik yang digunakan dalam penelitian ini adalah:

**Accuracy**

Mengukur proporsi seluruh prediksi yang benar dibandingkan dengan jumlah seluruh data pengujian.

**Precision**

Mengukur ketepatan prediksi model terhadap suatu kelas.

**Recall**

Mengukur kemampuan model dalam menemukan seluruh data yang sebenarnya termasuk dalam suatu kelas.

**F1-Score**

Merupakan rata-rata harmonis antara Precision dan Recall.

**Confusion Matrix**

Digunakan untuk melihat jumlah prediksi benar dan salah pada setiap kelas.

Untuk perbandingan antarkelas, hasil Macro Average juga diperhatikan agar performa setiap kelas memiliki bobot yang sama.

### 10.2 Evaluasi Tahap Pertama: Deteksi Daun Mangga

Pengujian deteksi dilakukan menggunakan 1.122 gambar testing dengan rincian:
- Mango_Leaf: 1.002 gambar.
- Not_Mango_Leaf: 120 gambar.

Hasil evaluasi CNN:

| Metrik | Hasil |
|---|---:|
| Accuracy | 95,72% |
| Macro Precision | 89,22% |
| Macro Recall | 88,07% |
| Macro F1-Score | 88,64% |
| Jumlah Prediksi Benar | 1.074 |
| Jumlah Prediksi Salah | 48 |

Hasil evaluasi MobileNetV2:

| Metrik | Hasil |
|---|---:|
| Accuracy | 99,29% |
| Macro Precision | 99,21% |
| Macro Recall | 97,03% |
| Macro F1-Score | 98,09% |
| Jumlah Prediksi Benar | 1.114 |
| Jumlah Prediksi Salah | 8 |

### 10.3 Confusion Matrix Deteksi

Urutan kelas pada confusion matrix adalah:
1. Mango_Leaf
2. Not_Mango_Leaf

Baris menunjukkan label sebenarnya (*actual label*), sedangkan kolom menunjukkan hasil prediksi model (*predicted label*).

**CNN:**

| Actual / Predicted | Mango_Leaf | Not_Mango_Leaf |
|---|---:|---:|
| Mango_Leaf | 980 | 22 |
| Not_Mango_Leaf | 26 | 94 |

**MobileNetV2:**

| Actual / Predicted | Mango_Leaf | Not_Mango_Leaf |
|---|---:|---:|
| Mango_Leaf | 1.001 | 1 |
| Not_Mango_Leaf | 7 | 113 |

Berdasarkan hasil tersebut, MobileNetV2 menghasilkan performa lebih tinggi dibandingkan CNN pada tahap deteksi.

### 10.4 Evaluasi Tahap Kedua: Klasifikasi Penyakit

Pengujian klasifikasi dilakukan menggunakan 960 gambar testing dari dataset MLD24.

Setiap kelas memiliki 120 gambar testing sehingga jumlah data pada setiap kategori seimbang.

Hasil evaluasi CNN:

| Metrik | Hasil |
|---|---:|
| Accuracy | 87,71% |
| Macro Precision | 88,18% |
| Macro Recall | 87,71% |
| Macro F1-Score | 87,77% |
| Jumlah Prediksi Benar | 842 |
| Jumlah Prediksi Salah | 118 |

Hasil evaluasi MobileNetV2:

| Metrik | Hasil |
|---|---:|
| Accuracy | 98,12% |
| Macro Precision | 98,15% |
| Macro Recall | 98,12% |
| Macro F1-Score | 98,12% |
| Jumlah Prediksi Benar | 942 |
| Jumlah Prediksi Salah | 18 |

### 10.5 Confusion Matrix Klasifikasi Penyakit

Urutan kelas yang digunakan:

1. Anthracnose
2. Bacterial_Canker
3. Cutting_Weevil
4. Die_Back
5. Gall_Midge
6. Healthy
7. Powdery_Mildew
8. Sooty_Mould

**CNN:**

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

**MobileNetV2:**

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

Keterangan singkatan:
- Anth. = Anthracnose
- Bact. = Bacterial Canker
- Cut. = Cutting Weevil
- Die. = Die Back
- Gall = Gall Midge
- Powdery = Powdery Mildew
- Sooty = Sooty Mould

### 10.6 Perbandingan Performa Model

Berikut perbandingan hasil evaluasi kedua model pada masing-masing tahap.

**Tahap Deteksi Daun Mangga**

| Metrik | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 95,72% | 99,29% |
| Macro Precision | 89,22% | 99,21% |
| Macro Recall | 88,07% | 97,03% |
| Macro F1-Score | 88,64% | 98,09% |

**Tahap Klasifikasi Penyakit**

| Metrik | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 87,71% | 98,12% |
| Macro Precision | 88,18% | 98,15% |
| Macro Recall | 87,71% | 98,12% |
| Macro F1-Score | 87,77% | 98,12% |

### 10.7 Analisis Hasil Evaluasi

Berdasarkan hasil pengujian, MobileNetV2 memperoleh nilai evaluasi lebih tinggi dibandingkan CNN pada kedua tahap klasifikasi.

Pada tahap deteksi, MobileNetV2 memperoleh accuracy sebesar 99,29%, sedangkan CNN memperoleh 95,72%.

Pada tahap klasifikasi penyakit, MobileNetV2 memperoleh accuracy sebesar 98,12%, sedangkan CNN memperoleh 87,71%.

Perbedaan tersebut menunjukkan bahwa MobileNetV2 memberikan performa lebih baik pada dataset pengujian yang digunakan.

Salah satu faktor yang dapat memengaruhi hasil tersebut adalah penggunaan bobot pretrained ImageNet pada MobileNetV2, sehingga model memiliki fitur awal yang telah dipelajari dari dataset gambar dalam skala besar.

Namun, hasil pengujian pada dataset tidak secara otomatis menjamin performa yang sama pada seluruh kondisi gambar di dunia nyata.

### 10.8 Lokasi File Hasil Evaluasi

Hasil evaluasi disimpan pada direktori `results/`.

File hasil evaluasi klasifikasi:
- `results/final_8class/cnn_report.csv`
- `results/final_8class/cnn_confusion_matrix.csv`
- `results/final_8class/mobilenetv2_report.csv`
- `results/final_8class/mobilenetv2_confusion_matrix.csv`
- `results/final_8class/model_comparison.csv`

Grafik training:
- `results/training_plots/detection_accuracy.png`
- `results/training_plots/detection_loss.png`
- `results/training_plots/classification_accuracy.png`
- `results/training_plots/classification_loss.png`

**Catatan:** Evaluasi pada menu Model Evaluation aplikasi berfokus pada model klasifikasi delapan kelas menggunakan 960 gambar testing MLD24. Hasil evaluasi deteksi dua kelas dilaporkan secara terpisah. Nilai accuracy kedua tahap tidak dijumlahkan atau digabungkan menjadi satu nilai accuracy sistem.

---

## 11. Struktur Direktori Proyek

Berikut gambaran struktur direktori LeafCare AI:

```text
LeafCare-AI/
│
├── app.py
├── preprocessing.py
├── requirements.txt
├── README.md
├── .gitignore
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
│   │   ├── cnn_report.csv
│   │   ├── cnn_confusion_matrix.csv
│   │   ├── mobilenetv2_report.csv
│   │   ├── mobilenetv2_confusion_matrix.csv
│   │   └── model_comparison.csv
│   │
│   ├── training_plots/
│   │   ├── detection_accuracy.png
│   │   ├── detection_loss.png
│   │   ├── classification_accuracy.png
│   │   └── classification_loss.png
│   │
│   └── ...
│
├── dataset/
│   └── Dataset disimpan secara lokal dan tidak diunggah ke GitHub.
│
└── .venv/
    └── Virtual environment lokal.
```

Keterangan:

| File atau Folder | Fungsi |
|---|---|
| `app.py` | Menjalankan aplikasi website LeafCare AI |
| `preprocessing.py` | Memuat dan mempersiapkan dataset klasifikasi |
| `requirements.txt` | Daftar library dan dependensi proyek |
| `models/` | Menyimpan model Deep Learning |
| `models/legacy_8class/` | Menyimpan model klasifikasi penyakit delapan kelas |
| `results/` | Menyimpan hasil evaluasi dan visualisasi |
| `dataset/` | Menyimpan dataset gambar secara lokal |
| `.venv/` | Lingkungan Python lokal |
| `.gitignore` | Mengatur file yang tidak disertakan dalam Git |

**Catatan:** Dataset dan virtual environment tidak disertakan dalam repository GitHub karena ukurannya besar dan tidak diperlukan untuk mengunduh kode sumber.

## 12. Instalasi dan Persiapan Lingkungan

Untuk menjalankan LeafCare AI secara lokal, diperlukan Python dan Git.

### 12.1 Clone Repository

Unduh repository menggunakan perintah:

```bash
git clone https://github.com/devcherie/LeafCare-AI.git
```

Masuk ke direktori proyek:

```bash
cd LeafCare-AI
```

### 12.2 Membuat Virtual Environment

Buat lingkungan virtual Python:

```bash
python -m venv .venv
```

Aktifkan virtual environment pada Linux atau Ubuntu:

```bash
source .venv/bin/activate
```

### 12.3 Menginstal Dependensi

Instal seluruh library yang diperlukan:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 12.4 Menyiapkan Dataset

Dataset tidak disertakan dalam repository GitHub.

Untuk menjalankan seluruh fitur yang membutuhkan dataset, pengguna perlu mengunduh dan menyiapkan dataset sesuai struktur direktori yang digunakan oleh kode program.

Dataset utama klasifikasi penyakit dapat diperoleh melalui:

https://data.mendeley.com/datasets/6dvpywm2m2/1

Dataset deteksi daun mangga juga membutuhkan data tambahan dari sumber yang dijelaskan pada bagian Dataset.

### 12.5 Menjalankan Aplikasi

Setelah dependensi terpasang dan file model tersedia, jalankan:

```bash
streamlit run app.py
```

Aplikasi akan dijalankan melalui server lokal Streamlit dan dapat dibuka menggunakan alamat lokal yang ditampilkan pada terminal.

## 13. Deployment

LeafCare AI dikembangkan menggunakan Streamlit sehingga dapat dipublikasikan melalui Streamlit Community Cloud.

Gambaran tahapan deployment:

1. Memastikan seluruh kode aplikasi tersedia di GitHub.
2. Memastikan file `requirements.txt` telah disiapkan.
3. Memastikan file model yang dibutuhkan tersedia dan dapat diakses.
4. Membuka Streamlit Community Cloud.
5. Menghubungkan akun GitHub.
6. Memilih repository LeafCare-AI.
7. Menentukan branch `main`.
8. Menentukan file utama `app.py`.
9. Melakukan proses deployment.
10. Memeriksa aplikasi setelah berhasil dijalankan.

Website Streamlit Community Cloud:

https://share.streamlit.io/

**Catatan kompatibilitas:** Versi Python dan TensorFlow pada lingkungan deployment harus saling kompatibel. Konfigurasi lokal yang berhasil belum tentu dapat langsung dijalankan pada layanan cloud. Dependensi dan ketersediaan file model perlu diperiksa kembali sebelum deployment.

---

## 14. Keterbatasan Sistem

Meskipun LeafCare AI telah melalui proses training dan evaluasi, terdapat beberapa keterbatasan yang perlu diperhatikan.

1. **Ketergantungan pada kualitas gambar**

   Hasil prediksi dapat dipengaruhi oleh pencahayaan, resolusi, sudut pengambilan gambar, dan kualitas gambar yang diunggah.

2. **Keterbatasan variasi dataset**

   Dataset yang digunakan memiliki karakteristik dan variasi gambar tertentu. Kondisi gambar di dunia nyata dapat berbeda dari data training dan testing.

3. **Ketidakseimbangan kelas pada deteksi**

   Jumlah gambar Mango_Leaf lebih banyak dibandingkan Not_Mango_Leaf. Oleh karena itu, evaluasi tidak hanya memperhatikan accuracy, tetapi juga precision, recall, dan macro F1-score.

4. **Pengujian eksternal masih terbatas**

   Pengujian tambahan menggunakan gambar di luar dataset dilakukan sebagai pemeriksaan awal. Pengujian tersebut belum cukup untuk membuktikan kemampuan generalisasi model pada seluruh kondisi lapangan.

5. **Bukan pengganti diagnosis ahli**

   Hasil prediksi merupakan estimasi berdasarkan pola gambar yang dipelajari model. Hasil tersebut sebaiknya digunakan sebagai informasi awal dan bukan sebagai satu-satunya dasar pengambilan keputusan penanganan tanaman.

## 15. Kesimpulan

LeafCare AI berhasil dikembangkan sebagai aplikasi berbasis website yang menerapkan Deep Learning untuk mendeteksi daun mangga dan mengklasifikasikan penyakitnya.

Sistem menggunakan pendekatan Two-Stage Classification yang terdiri dari deteksi daun mangga dan klasifikasi penyakit ke dalam delapan kategori.

Dua arsitektur yang diimplementasikan adalah CNN dan MobileNetV2. Berdasarkan hasil evaluasi pada dataset pengujian:

- Pada tahap deteksi, MobileNetV2 memperoleh accuracy sebesar 99,29%, sedangkan CNN memperoleh 95,72%.
- Pada tahap klasifikasi penyakit, MobileNetV2 memperoleh accuracy sebesar 98,12%, sedangkan CNN memperoleh 87,71%.

Berdasarkan hasil tersebut, MobileNetV2 menunjukkan performa lebih baik pada kedua tahap berdasarkan dataset pengujian yang digunakan.

Aplikasi ini diharapkan dapat menjadi salah satu contoh penerapan teknologi Deep Learning dalam bidang pertanian, khususnya untuk membantu proses identifikasi penyakit daun mangga melalui citra digital.

## 16. Referensi Dataset

Berikut sumber dataset yang digunakan dalam pengembangan LeafCare AI:

1. **Mango Leaf Disease Dataset (MLD24)**  
   Mendeley Data:  
   https://data.mendeley.com/datasets/6dvpywm2m2/1  
   DOI: `10.17632/6dvpywm2m2.1`  
   Lisensi: CC BY 4.0

2. **Mango Pest Dataset**  
   Hugging Face:  
   https://huggingface.co/datasets/Project-AgML/mango_pest_original_classification

3. **PlantDoc Dataset**  
   Hugging Face:  
   https://huggingface.co/datasets/Project-AgML/plant_doc_classification

4. **CIFAR-10 Dataset**  
   University of Toronto:  
   https://www.cs.toronto.edu/~kriz/cifar.html

## 17. Referensi Teknologi

- TensorFlow: https://www.tensorflow.org/
- Keras: https://keras.io/
- Streamlit: https://streamlit.io/
- MobileNetV2: https://arxiv.org/abs/1801.04381
- Scikit-learn: https://scikit-learn.org/

## 18. Pengembang

**LeafCare AI** dikembangkan sebagai proyek Ujian Akhir Praktikum (UAP) mata kuliah Pembelajaran Mesin.

| Informasi | Keterangan |
|---|---|
| Nama Proyek | LeafCare AI |
| Bidang | Deep Learning dan Image Classification |
| Tema | FARM |
| Bahasa Pemrograman | Python |
| Framework Deep Learning | TensorFlow / Keras |
| Framework Website | Streamlit |
| Repository | https://github.com/devcherie/LeafCare-AI |

---

<p align="center">
  <b>LeafCare AI</b><br>
  Deep Learning for Mango Leaf Detection and Disease Classification
</p>

