# Alasan Migrasi ke YuNet + SFace

## Latar belakang

Versi awal menggunakan Haar Cascade untuk menemukan wajah dan LBPH untuk
mencocokkan wajah yang terdaftar. Dalam penggunaan awal, hasil deteksi dan
pencocokan belum konsisten ketika pencahayaan, posisi kamera, atau lingkungan
berubah. Proyek kemudian beralih ke pipeline YuNet + SFace agar deteksi dan
pencocokan identitas menggunakan komponen yang lebih sesuai dengan kebutuhan
tersebut.

Perubahan ini adalah keputusan teknis untuk prototipe, bukan klaim bahwa satu
metode selalu lebih akurat pada semua kamera, wajah, atau kondisi.

## Peran masing-masing komponen

- **YuNet (`FaceDetectorYN`)** mendeteksi area wajah dan titik penanda wajah
  yang dibutuhkan pada tahap penyelarasan.
- **SFace (`FaceRecognizerSF`)** menyelaraskan wajah, lalu mengekstrak fitur
  numerik 128 dimensi. Program membandingkan fitur tersebut menggunakan skor
  kemiripan kosinus.
- **Penyesuaian cahaya adaptif** membantu menormalkan sebagian variasi
  kecerahan sebelum deteksi. Ini tidak dapat memulihkan detail yang hilang
  akibat gambar terlalu gelap, blur, atau tertutup.
- **Ambang skor, margin antarkandidat, dan konfirmasi beberapa frame**
  digunakan untuk menghindari keputusan berdasarkan satu hasil yang lemah.
  Nilai-nilai tersebut perlu dikalibrasi pada perangkat dan lingkungan
  penggunaan yang sebenarnya.

## Dampak pada alur program

Pendaftaran mengambil foto melalui kamera dan menyimpannya secara lokal.
Proses latihan menjalankan deteksi dan ekstraksi fitur dari foto tersebut,
lalu menyimpan fitur untuk pencocokan berikutnya. Saat program berjalan,
pipeline yang sama memproses frame kamera; setelah identitas cocok, pemeriksaan
kedipan dijalankan sebelum perintah buka kunci dikirim ke Arduino. Log
kehadiran disimpan secara lokal di SQLite.

Pemisahan deteksi, ekstraksi fitur, dan pencocokan juga membuat tahapan
pipeline lebih mudah diuji dan dikalibrasi secara terpisah. Model ONNX
YuNet dan SFace diperlukan saat runtime.

## Batasan dan privasi

YuNet + SFace bukan jaminan bahwa pengenalan akan berhasil dalam semua kondisi.
Perubahan pencahayaan, sudut, kualitas kamera, dan variasi data latihan masih
dapat memengaruhi hasil. Pemeriksaan kedipan adalah liveness sederhana dan
tidak dirancang untuk menahan semua bentuk serangan, seperti pemutaran ulang
video. Proyek ini ditujukan sebagai prototipe edukasi, bukan sistem keamanan
siap produksi.

Dokumen ini menjelaskan alasan teknis secara umum dan tidak memuat nama,
foto, skor uji per orang, atau catatan kehadiran. Dataset foto, label nama,
fitur wajah hasil latihan, dan database kehadiran harus tetap dikelola secara
lokal dan tidak disertakan dalam repo publik.
