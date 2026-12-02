# 🚲 Cyclistic Bike-Share Data Engineering & Analytics Pipeline

## Deskripsi Proyek

Proyek ini merupakan **Data Engineering & Machine Learning Pipeline** _end-to-end_ untuk menganalisis pola perjalanan serta perilaku pengguna layanan berbagi sepeda (_bike-sharing_) **Cyclistic / Divvy Chicago** (periode April 2021 – Maret 2022, mencakup **5.723.532 baris** transaksi).

Pipeline dirancang mengikuti arsitektur **Medallion (Bronze -> Silver -> Gold)**, diorkestrasi secara otomatis menggunakan **Apache Airflow**, diproses secara terdistribusi menggunakan **Apache Spark (PySpark)**, dan bermuara pada **PostgreSQL** (`cyclistic_dw`) untuk divisualisasikan menggunakan **Power BI Desktop**.

---

## 🏗️ Arsitektur Data

- **Ingestion (Bronze Layer):** Pembacaan dan validasi skema 12 file CSV bulanan mentah (`YYYYMM-divvy-tripdata.csv`) dari zona _Raw_ tanpa mengubah data sumber asli.
- **Transformation (Silver Layer):** Standardisasi skema ID stasiun (`string`), pembersihan anomali (durasi negatif & perjalanan operasional gudang/perawatan), penandaan _outlier_ (`< 1 menit` dan `> 24 jam`), serta _feature engineering_ (durasi perjalanan, jarak lurus _Haversine displacement_, penanda akhir pekan, dan jam sibuk) menggunakan **PySpark** dalam format Parquet terpartisi bulanan (`tahun_bulan`).
- **Load & Serving (Gold Layer):** Pembentukan skema _Star Schema_ (tabel fakta teragregasi dan tabel dimensi stasiun, waktu, jenis sepeda, serta tipe pengguna) yang dimuat ke **PostgreSQL** agar ringan dibaca oleh dasbor BI.
- **Orchestration:** **Apache Airflow** digunakan untuk menjadwalkan pemrosesan _batch_ bulanan secara berurutan (`max_active_runs=1`) dengan fitur `catchup=True` yang dibatasi pada rentang April 2021 – Maret 2022.
- **Analytics & Machine Learning:** Pengujian hipotesis statistik serta pemodelan klasifikasi (`scikit-learn`) untuk mengidentifikasi ciri perjalanan pengguna kasual (_casual_) yang berpola mirip pengguna komuter (_member_) sebagai dasar rekomendasi kampanye pemasaran.

Dasbor Streamlit / BI

```

| Lapisan | Isi dan proses |
|---|---|
| **Bronze** (`data/raw/`) | 12 CSV asli disimpan tanpa diubah. Tugas `validate_raw_csv` memeriksa file bulan terjadwal tersedia dan tidak kosong. |
| **Silver** (`data/silver/`) | PySpark (`src/transform/clean_trips.py`): konversi zona waktu ke `America/Chicago`, penyeragaman ID stasiun menjadi *string*, pembuangan durasi negatif dan stasiun internal/perawatan, penandaan anomali (`is_false_start` untuk < 1 menit di stasiun sama, `is_outlier_24h` untuk > 24 jam), serta fitur turunan (durasi, jarak Haversine, jam, hari, akhir pekan). Hasil: 5.722.346 baris, Parquet dipartisi per bulan. |
| **Gold** (PostgreSQL `cyclistic_dw`) | *Star Schema* (`src/load/schema_ddl.sql`, `load_gold_dw.py`): tabel fakta teragregasi `fact_trips_agg` dan dimensi `dim_date`, `dim_time`, `dim_stations`, `dim_bike_type`, `dim_user_type`. Hasil model dimuat ke `ml_conversion_targets` (`load_ml_targets.py`). |
| **Orkestrasi** | DAG `cyclistic_medallion_pipeline` (Apache Airflow): `validate_raw_csv >> transform_to_silver >> load_to_gold_dw`, jadwal `@monthly`, `catchup=True` untuk 12 periode, `max_active_runs=1` agar aman di laptop dengan RAM terbatas. |

---

## 📊 Analisis dan Model

- **Statistik deskriptif dan uji hipotesis** (`cyclistic_hipotesis.ipynb`): tiga hipotesis diuji dengan koreksi Bonferroni, dilengkapi ukuran efek dan analisis sensitivitas tanpa `docked_bike`. Hasil ada di `output/hipotesis/`.
- **Model klasifikasi** (`cyclistic_ml_model.ipynb`): membandingkan Dummy, Logistic Regression, dan Gradient Boosting (`HistGradientBoostingClassifier`) untuk membedakan perjalanan member dan casual. Perjalanan casual yang berpola mirip member diringkas per stasiun × hari × jam × jenis sepeda (`output/ml_targets.csv`).
  - Fitur hanya yang diketahui saat perjalanan dimulai (lokasi awal, jam, hari, bulan, jenis sepeda). `ride_id`, durasi, dan jarak tidak dipakai untuk mencegah kebocoran data. `docked_bike` dikeluarkan karena hanya dipakai casual.
  - Hasil pada data uji: AUC 0,711, akurasi 0,662, F1 0,731. AUC berbasis waktu 0,677. Target awal akurasi/F1 ≥ 80% **tidak tercapai**, sehingga model dipakai sebagai alat bantu membaca pola, bukan prediktor yang akurat.
  - Tingkat prioritas segmen: **Tinggi** bila minimal 30 perjalanan casual dan skor ≥ 1,0; **Sedang** bila minimal 30 perjalanan dan skor > 0,4; selain itu **Rendah**.
- **Dasbor** (`output/app.py`): aplikasi Streamlit dengan filter bulan, jenis sepeda, tipe pengguna, dan hari kerja/akhir pekan. Data di PostgreSQL juga dapat dihubungkan ke Power BI Desktop.
---

## 📂 Struktur Repositori

```

cyclistic-pipeline/
├── dags/ # DAG Airflow (cyclistic_pipeline_dag.py)
├── src/
│ ├── transform/ # clean_trips.py (PySpark, Bronze → Silver)
│ └── load/ # schema_ddl.sql, load_gold_dw.py, load_ml_targets.py
├── output/ # hasil analisis dan model
│ ├── app.py # dasbor Streamlit
│ ├── ml_targets.csv # segmen target promosi hasil model
│ ├── model_report.json, feature_importance.\*, roc_curve.png
│ └── hipotesis/ # tabel dan grafik uji hipotesis
├── cyclistic_hipotesis.ipynb # EDA dan uji hipotesis
├── cyclistic_ml_model.ipynb # pemodelan klasifikasi
├── docker-compose.yml # Airflow, PostgreSQL (metadata dan warehouse)
├── Dockerfile # Airflow + Java + PySpark
├── .env.example # contoh konfigurasi (salin menjadi .env)
├── data/ # raw/ dan silver/ (TIDAK DI-COMMIT)
└── logs/ # log Airflow (TIDAK DI-COMMIT)

````

Folder `data/` tidak diunggah ke GitHub karena ukurannya besar. Arsip `silver.zip` dan `cyclistic_dw.backup` dibagikan lewat Google Drive tim.

---

## 🚀 Cara Menjalankan

**1. Siapkan konfigurasi dan data**

```bash
cp .env.example .env            # lalu isi username, password, nama DB, dan port DW
mkdir -p data/raw               # letakkan 12 file YYYYMM-divvy-tripdata.csv di sini
````

**2. Jalankan layanan Docker**

```bash
docker compose up -d --build
```

Empat layanan aktif: `postgres-airflow`, `postgres-warehouse`, `airflow-webserver`, dan `airflow-scheduler`.

**3. Jalankan pipeline.** Buka Airflow di <http://localhost:8080>, aktifkan DAG `cyclistic_medallion_pipeline`, dan biarkan 12 periode (April 2021 – Maret 2022) diproses berurutan.

**4. Analisis dan model.** Jalankan `cyclistic_hipotesis.ipynb` lalu `cyclistic_ml_model.ipynb` pada `data/silver/`. Notebook model menghasilkan `output/ml_targets.csv`, yang kemudian dimuat ke tabel `ml_conversion_targets` dengan `src/load/load_ml_targets.py`.

**5. Buka dasbor** (membutuhkan `streamlit`, `plotly`, `pandas`, `numpy`):

```bash
python -m streamlit run output/app.py
```

Jalankan perintah dari folder proyek (root) agar `data/silver` dan `output/ml_targets.csv` ditemukan.


## Tim Pengembang

1. Kharizma Rizkiah (H1101241050) - Project Lead, Data Architect, & Marketing Analyst
2. Regisha Sheren (H1101241036) - Data Engineer (Ingestion, PySpark Pipeline, Airflow Orchestration, Data Warehouse)
3. Febrianti Khumairoh (H1101241006) - Data Scientist & BI Analyst (EDA, Statistical Testing, Machine Learning, Dashboard)
