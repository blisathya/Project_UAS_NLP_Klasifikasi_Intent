# Project UAS NLP – Klasifikasi Intent Pertanyaan Mahasiswa FAST

**Judul lengkap:** Klasifikasi Intent Pertanyaan Mahasiswa pada Layanan Informasi Akademik Fakultas Sains dan Teknologi Menggunakan TF-IDF dan Support Vector Machine (SVM)

**Mahasiswa:** I Gede Sathya Adi Wijaya (2313231015)  
**Mata kuliah:** Pemrosesan Bahasa Alami (MKP04)  
**Dosen:** I Made Anom Mahartha Dinata, S.Kom., M.Kom.  
**Fakultas/Universitas:** Informatika / UHN I Gusti Bagus Sugriwa Denpasar

Kelanjutan proyek UTS: pipeline offline (latih & evaluasi model) + pipeline online (inferensi pada input baru, log, umpan balik).

## Struktur

```
project_uas_nlp/
├── data/                  # dataset mentah UTS
├── artifacts/             # matriks TF-IDF, split, vectorizer dari UTS
├── models/                # model terlatih, label_map, config, evaluasi
├── offline/               # preprocess + train_and_eval
├── online/                # predict, demo CLI, batch demo
├── logs/                  # log_demo.csv (anonim)
├── notebooks/
├── docs/                  # laporan & PPT
├── requirements.txt
└── README.md
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Pipeline Offline (membangun model)

```bash
python offline/train_and_eval.py
```

Menggunakan artefak UTS (TF-IDF sudah di-fit hanya pada train). Melatih SVM linear (baseline), Logistic Regression, Multinomial NB, dan Random Forest. Model utama yang disimpan: **SVM linear** (sesuai rencana UTS).

Hasil utama (test set, seed=42):
- SVM linear: macro-F1 ≈ 0.95
- Logistic Regression: macro-F1 ≈ 0.95
- Naive Bayes: macro-F1 ≈ 0.93
- Random Forest: macro-F1 = 1.00 (data sintetis kecil; kurang informatif untuk error analysis)

Berkas tersimpan di `models/`: `model.joblib`, `tfidf_vectorizer.joblib`, `label_map.json`, `config.json`, `eval_summary.json`, `confusion_matrix.csv`.

## Pipeline Online (menggunakan model)

```bash
python online/predict.py
# atau batch contoh:
python online/demo_batch.py
```

- Validasi input kosong / terlalu pendek / terlalu panjang
- Preprocessing identik dengan UTS (tidak fit ulang)
- Prediksi intent + jawaban template
- Log anonim ke `logs/log_demo.csv` (waktu respons, feedback)

## Contoh input → output

| Input | Intent |
|-------|--------|
| Kapan jadwal UAS semester ini keluar? | tanya_jadwal |
| Gimana cara isi KRS online? | tanya_krs |
| Nilai praktikum saya belum muncul | tanya_nilai |
| (kosong) | error: input kosong |

## Reproduksibilitas

- Seed = 42
- Split dan vectorizer diwarisi dari UTS (tidak diubah)
- Uji dari folder baru: `pip install -r requirements.txt` lalu `python online/demo_batch.py` tanpa pelatihan ulang.

## Lisensi & sumber

Dataset sintetis untuk keperluan akademik. Kode memakai scikit-learn, Sastrawi, joblib (lisensi masing-masing pustaka).
