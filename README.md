# Prototipe Absensi dan Kunci Ruangan dengan Pengenalan Wajah
Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta. Lisensi MIT.

Proyek edukasi yang menggabungkan pengenalan wajah, pemeriksaan kedipan
sederhana, pencatatan kehadiran, dan kendali servo pada maket kunci.
Program menyediakan antarmuka web lokal berbasis Flask serta menu desktop.

> Ini adalah prototipe edukasi. Pemeriksaan kedipan merupakan demonstrasi
> liveness dasar, bukan jaminan perlindungan dari semua teknik spoofing atau
> pengganti sistem kontrol akses siap produksi.

## Gambaran alur

1. Kamera mengambil frame video.
2. YuNet mendeteksi wajah; SFace menyelaraskan wajah dan menghasilkan fitur
   untuk dicocokkan dengan data pendaftaran lokal.
3. Program menilai skor kemiripan kosinus, ambang, margin antarkandidat, dan
   konfirmasi beberapa frame.
4. Setelah identitas cocok, pemeriksaan kedipan dijalankan. Jika lolos,
   program mengirim perintah serial ke Arduino untuk menggerakkan servo.
5. Catatan kehadiran disimpan secara lokal menggunakan SQLite.

Pengenalan dan pemrosesan video dilakukan menggunakan OpenCV dan model ONNX
YuNet + SFace. Hasil tetap dipengaruhi kondisi kamera, pencahayaan, sudut
wajah, serta data pendaftaran; ambang perlu dikalibrasi untuk lingkungan
penggunaan.

## Komponen utama

- `app.py`: aplikasi web lokal.
- `smart_lock.py`: menu desktop untuk pendaftaran, pelatihan, dan menjalankan
  sistem.
- `inti_visi.py`: fungsi visi komputer, model, liveness, dan pengaturan kamera.
- `daftar_wajah.py`, `latih_model.py`, `absensi_kunci.py`: alur desktop dalam
  skrip terpisah.
- `kunci_servo.ino`: program Arduino untuk kendali servo.
- `face_detection_yunet.onnx`, `face_recognition_sface.onnx`: model yang
  dibutuhkan saat runtime.
- `MIGRASI_KE_YUNET_SFACE.md`: penjelasan umum alasan migrasi dan
  pertimbangan teknisnya.

## Menjalankan

1. Pasang Python 3.9 atau lebih baru dan dependensi:

   ```powershell
   pip install -r requirements.txt
   ```

2. Pastikan dua berkas model ONNX tersedia di folder proyek.
3. Sesuaikan `PORT_SERIAL` dan pengaturan kamera di `inti_visi.py` bila perlu.
4. Jalankan antarmuka web dengan `python app.py`, atau menu desktop dengan
   `python smart_lock.py`.
5. Daftarkan wajah, latih model, lalu jalankan sistem. Data pendaftaran dan
   hasil pelatihan dibuat secara lokal.

Untuk sambungan Arduino, unggah `kunci_servo.ino` ke board dan sambungkan
servo sesuai konfigurasi pada program.

## Privasi dan penggunaan data

Jangan commit foto pendaftaran, label nama, fitur wajah hasil pelatihan, atau
database kehadiran. File lokal yang perlu dikecualikan dari repo antara lain
`dataset/`, `labels.json`, `wajah_sface.pkl`, `trainer.yml`, dan
`absensi.db`. Gunakan data hanya dengan izin yang sesuai dan simpan secara
lokal. Model ONNX pralatih berbeda dari data hasil pendaftaran; periksa
ketentuan lisensi/atribusi model sebelum mendistribusikannya.

## Batasan

Pencocokan wajah dan pemeriksaan kedipan tidak menjamin identifikasi atau
deteksi spoofing yang sempurna. Uji dan kalibrasi sistem pada perangkat serta
kondisi yang relevan sebelum demonstrasi. Proyek ini tidak ditujukan untuk
penggunaan keamanan produksi.
