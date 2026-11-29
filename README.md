# Peramalan dan Klasifikasi UYD di Indonesia (ARIMAX dan Regresi Logistik Multinomial)

Dashboard Streamlit untuk Tugas Besar Proyek Sains Data, Program Studi Sains Data, Institut Teknologi Sumatera.

Isi aplikasi:
- Ringkasan hasil, data dan EDA, peramalan ARIMA/ARIMAX, klasifikasi, uji kekokohan Idulfitri (dibaca dari CSV keluaran notebook di berkas CSV)
- Simulasi: peramalan UYD 1–12 bulan ke depan dengan skenario pertumbuhan uang elektronik, dan klasifikasi bulan berikutnya

## Menjalankan di komputer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repositori GitHub (publik), lalu unggah semua isi folder ini (`app.py`, `requirements.txt`, folder `.streamlit/`).
2. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Isi: Repository = repositori tadi, Branch = `main`, Main file path = `app.py`.
5. Klik **Deploy**. Build pertama memakan waktu beberapa menit. Tautan `*.streamlit.app` yang muncul bisa dikirim ke dosen.

Data mentah tidak diperlukan oleh aplikasi; yang dipakai adalah `dataset_bersih.csv` dan CSV hasil lainnya.
