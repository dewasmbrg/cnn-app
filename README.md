# Aplikasi Klasifikasi Gambar CNN (CIFAR-10)

Aplikasi web sederhana menggunakan **Streamlit** untuk menerima input gambar
dan menampilkan hasil prediksi dari model CNN (ResNet50 transfer learning
yang sudah di-tuning, dilatih pada dataset CIFAR-10).

## Struktur Folder
```
cnn-app/
├── app.py              # kode aplikasi Streamlit
├── requirements.txt    # daftar library yang dibutuhkan
├── best_model.h5        # <-- WAJIB ditambahkan manual, hasil training temanmu
└── README.md
```

## Langkah Penting Sebelum Menjalankan
1. Jalankan script training (`model.py`) sampai selesai, sehingga file
   `best_model.h5` terbentuk.
2. **Copy file `best_model.h5` ke dalam folder `cnn-app/` ini**, sejajar dengan `app.py`.
   Tanpa file ini aplikasi tidak akan bisa memuat model.

## Cara Menjalankan di Lokal
```bash
# 1. Buat virtual environment (opsional tapi disarankan)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
```
Aplikasi akan terbuka otomatis di browser, biasanya di `http://localhost:8501`.

## Cara Deploy ke Streamlit Community Cloud (gratis)
1. Push folder ini (termasuk `best_model.h5`, `app.py`, `requirements.txt`) ke repo GitHub.
   - Catatan: jika `best_model.h5` berukuran besar (>100MB), gunakan Git LFS,
     atau upload model ke Hugging Face Hub lalu load lewat URL di `app.py`.
2. Buka https://share.streamlit.io, login dengan akun GitHub.
3. Klik "New app", pilih repo dan file `app.py`.
4. Deploy — selesai.

## Cara Deploy ke Hugging Face Spaces (alternatif)
1. Buat Space baru di https://huggingface.co/spaces, pilih SDK **Streamlit**.
2. Upload `app.py`, `requirements.txt`, dan `best_model.h5` ke Space tersebut
   (lewat web UI atau `git push`).
3. Space akan otomatis build dan menjalankan aplikasi.

## Fitur Aplikasi
- Upload gambar (jpg/png).
- Preprocessing otomatis: resize ke 32x32 piksel dan normalisasi (sesuai training).
- Menampilkan kelas prediksi + persentase keyakinan.
- Menampilkan grafik probabilitas untuk semua 10 kelas CIFAR-10:
  airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Untuk Bagian Testing & Dokumentasi (Poin 3 Tugas)
Saran pengujian yang bisa kamu lakukan dan dokumentasikan di laporan:
- Coba upload beberapa foto baru (bukan dari dataset CIFAR-10) untuk tiap
  kelas, catat apakah prediksi benar dan berapa confidence-nya.
- Perhatikan bahwa foto beresolusi tinggi akan diperkecil paksa ke 32x32,
  sehingga detail hilang — ini bisa jadi salah satu temuan/keterbatasan
  yang menarik untuk didiskusikan di laporan (mis. model sensitif terhadap
  resize dan kompresi gambar).
- Screenshot hasil prediksi untuk beberapa contoh (benar & salah) sebagai
  bukti dokumentasi.
