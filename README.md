# Peramalan dan Klasifikasi Uang Kartal yang Diedarkan (UYD) di Indonesia Berdasarkan Transaksi Uang Elektronik Menggunakan ARIMAX dan Regresi Logistik Multinomial

Dashboard Streamlit untuk Proyek Tugas Besar Sains Data, Program Studi Sains Data, Fakultas Sains, Institut Teknologi Sumatera.

Aplikasi: https://project-sains-data-kelompok7-psd.streamlit.app

## Tim

| Nama | NIM |
|---|---|
| Nydia Manda Putri | 123450018 |
| Dea Amanda | 123450006 |
| May Talitha Dahlia | 123450009 |

Dosen pengampu: Tirta Setiawan, S.Pd., M.Si.

## Ringkasan penelitian

Penelitian ini menguji apakah nilai transaksi uang elektronik membantu meramalkan dan mengklasifikasikan perubahan bulanan UYD.

- Variabel Y: Uang Kartal yang Diedarkan (UYD), Rp miliar
- Variabel X: Nilai Transaksi Uang Elektronik, Rp miliar
- Data: bulanan, Januari 2011 sampai Agustus 2026 (188 observasi), sumber Bank Indonesia, Statistik Sistem Pembayaran dan Infrastruktur Pasar Keuangan (SPIP)
- Pembagian data: training Januari 2011 sampai Desember 2023 (156 bulan), testing Januari 2024 sampai Agustus 2026 (32 bulan)
- Metode: ARIMA dan ARIMAX pada ln(UYD) untuk peramalan, regresi logistik multinomial untuk klasifikasi perubahan bulanan

### Hasil utama (data testing, 32 bulan)

| Model | MAE (Rp miliar) | RMSE (Rp miliar) | sMAPE (%) |
|---|---|---|---|
| ARIMA (1,1,1)(1,1,1)[12] | 74.101 | 91.278 | 6,32 |
| ARIMAX (2,1,1)(0,1,1)[12] | 53.689 | 66.046 | 4,58 |
| Naive | 104.920 | 130.223 | 8,97 |

- Pada peramalan multi-step, RMSE ARIMAX lebih kecil 27,6% daripada ARIMA. Pada peramalan satu langkah selisihnya kecil, dan RMSE ARIMAX sedikit lebih tinggi.
- Setelah efek Idulfitri dikontrol dengan dummy, keunggulan ARIMAX menyusut menjadi 3,5% dan koefisien uang elektronik tidak lagi signifikan (p = 0,765). Sebagian asosiasi pada model utama kemungkinan mencerminkan pola hari raya.
- Klasifikasi (Model B, uang elektronik lag-1): akurasi 90,6%, macro-F1 0,880, AUC makro 0,981, dibandingkan baseline kelas mayoritas dengan akurasi 71,9% dan macro-F1 0,279. Model tanpa uang elektronik mencapai macro-F1 0,918, sehingga tambahan uang elektronik tidak terbukti meningkatkan klasifikasi.
- Hasil ini menunjukkan asosiasi, bukan hubungan sebab-akibat. Testing hanya 32 bulan dan kelas minoritas hanya 4 dan 5 bulan.

## Model terbaik

**Peramalan UYD**

- Model utama terbaik pada 32 bulan testing (multi-step): **ARIMAX (2,1,1)(0,1,1)[12]**, dengan RMSE 66.046 dan sMAPE 4,58%, lebih baik daripada ARIMA (91.278 dan 6,32%) dan baseline naive (130.223 dan 8,97%). Ini peramalan bersyarat karena nilai uang elektronik aktual dipakai pada periode testing.
- Keunggulan ini tidak konsisten. Pada peramalan satu langkah, MAE dan sMAPE ARIMAX sedikit lebih rendah, tetapi RMSE ARIMA lebih rendah (28.439 vs 28.669). Pada validasi 2022 sampai 2023, ARIMA juga lebih baik (RMSE 44.458 vs 52.439).
- Dengan dummy Idulfitri, RMSE multi-step terendah dicapai ARIMAX + Idulfitri (1,1,1)(1,1,1)[12] sebesar 62.096, hanya 3,5% di bawah ARIMA + Idulfitri (64.356). Sebagian besar keunggulan ARIMAX pada model utama berasal dari efek hari raya.

**Klasifikasi perubahan bulanan UYD**

- Model utama: **regresi logistik multinomial Model B** (uang elektronik lag-1), dengan akurasi 90,6%, macro-F1 0,880, dan AUC makro 0,981. Semua model klasifikasi mengalahkan baseline kelas mayoritas (akurasi 71,9%, macro-F1 0,279).
- Model B dipertahankan sebagai model utama karena menjawab pertanyaan penelitian tentang peran uang elektronik. Skor tertinggi justru model tanpa uang elektronik (Model A), model uang elektronik bulan berjalan (Model C), dan Model B ditambah dummy Idulfitri (Model D), semuanya dengan akurasi 93,8% dan macro-F1 0,918. Selisihnya setara satu bulan dari 32 bulan testing, sehingga tidak boleh ditafsirkan berlebihan.
- Regresi logistik menentukan kelas perubahan lebih baik daripada kelas yang diturunkan dari ramalan ARIMA, lalu ARIMAX.

**Kesimpulan:** uang elektronik berasosiasi positif dengan UYD, tetapi pada data ini belum terbukti menambah akurasi peramalan maupun klasifikasi setelah efek hari raya dikontrol.

## Isi aplikasi

Aplikasi memiliki enam tab:

1. Ringkasan: indikator utama dan pertanyaan penelitian
2. Data dan EDA: tren, musiman, dan hubungan UYD dengan uang elektronik
3. Peramalan: aktual vs peramalan ARIMA dan ARIMAX, metrik multi-step dan satu langkah, serta galat per bulan
4. Klasifikasi: confusion matrix, perbandingan set fitur, laporan klasifikasi, serta AUC dan average precision
5. Uji kekokohan: pengaruh dummy Idulfitri
6. Simulasi: peramalan UYD 1 sampai 12 bulan setelah data terakhir (mulai Sep 2026) dengan skenario pertumbuhan uang elektronik, dan klasifikasi bulan setelah data terakhir

Seluruh hasil dibaca dari berkas CSV keluaran notebook, yaitu `dataset_bersih.csv`, `hasil_peramalan_testing.csv`, `perbandingan_metrik.csv`, `perbandingan_metrik_satu_langkah.csv`, `baseline_peramalan.csv`, `koefisien_x_arimax.csv`, `analisis_kekokohan_idulfitri.csv`, `ringkasan_tahunan.csv`, dan lima berkas `klasifikasi_*.csv`. Data mentah tidak diperlukan oleh aplikasi.

## Menjalankan di komputer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Memperbarui hasil

1. Letakkan `Dataset.xlsx` satu folder dengan notebook, lalu jalankan semua sel. Hasilnya tersimpan di folder `output_analisis/`.
2. Salin ke repositori berkas CSV yang tercantum di atas, lalu timpa berkas lama.
3. Streamlit Community Cloud akan men-deploy ulang secara otomatis setelah ada commit baru ke branch `main`.

## Berkas pada repositori

- `app.py`: aplikasi Streamlit
- `requirements.txt`: daftar pustaka
- `*.csv`: hasil analisis dari notebook