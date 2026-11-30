import json
import os
import sqlite3
import time
import cv2

from inti_visi import (
   AMBANG_CONFIDENCE,
   BAUD_SERIAL,
   BERKAS_DB,
   BERKAS_LABEL,
   BERKAS_MODEL,
   PORT_SERIAL,
   WAKTU_TUNGGU_ULANG,
   PelacakLiveness,
   ambil_pengklasifikasi_mata,
   ambil_pengklasifikasi_wajah,
   buat_clahe,
   terapkan_clahe,
)


def siapkan_database():
   koneksi = sqlite3.connect(BERKAS_DB)
   koneksi.execute(
       "CREATE TABLE IF NOT EXISTS absensi "
       "(id INTEGER PRIMARY KEY AUTOINCREMENT, "
       " nama TEXT, waktu TEXT, status TEXT)"
   )
   koneksi.commit()
   return koneksi


def catat_kehadiran(koneksi, nama):
   waktu = time.strftime("%Y-%m-%d %H:%M:%S")
   koneksi.execute(
       "INSERT INTO absensi (nama, waktu, status) VALUES (?, ?, ?)",
       (nama, waktu, "HADIR"),
   )
   koneksi.commit()
   print(f"Tercatat: {nama} pada {waktu}.")


def hubungkan_arduino():
   try:
       import serial

       hubungan = serial.Serial(PORT_SERIAL, BAUD_SERIAL, timeout=1)
       time.sleep(2)
       print(f"Arduino tersambung di {PORT_SERIAL}.")
       return hubungan
   except Exception as e:
       print(f"Arduino tidak tersambung ({e}). Jalan mode simulasi.")
       return None


def buka_kunci(hubungan):
   if hubungan is None:
       print("SIMULASI: kunci dibuka.")
       return "SIMULASI"
   hubungan.write(b"OPEN\n")
   balasan = hubungan.readline().decode("utf-8", errors="ignore").strip()
   print(f"Perintah OPEN dikirim ke Arduino. Balasan: {balasan or '-'}")
   return balasan


def main():
   if not os.path.exists(BERKAS_MODEL) or not os.path.exists(BERKAS_LABEL):
       print("Model belum dilatih. Jalankan latih_model.py dulu.")
       return

   with open(BERKAS_LABEL) as f:
       label_ke_nama = json.load(f)

   pengenal = cv2.face.LBPHFaceRecognizer_create()
   pengenal.read(BERKAS_MODEL)
   pengklasifikasi_wajah = ambil_pengklasifikasi_wajah()
   pengklasifikasi_mata = ambil_pengklasifikasi_mata()
   clahe = buat_clahe()
   koneksi = siapkan_database()
   hubungan = hubungkan_arduino()

   kamera = cv2.VideoCapture(0)
   if not kamera.isOpened():
       print("Kamera tidak bisa dibuka.")
       return

   pelacak = PelacakLiveness()
   terakhir_absen = {}

   print("Sistem berjalan. Tekan q untuk keluar.")
   while True:
       berhasil, frame = kamera.read()
       if not berhasil:
           break

       sekarang = time.time()
       abu_mentah = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
       abu_clahe = terapkan_clahe(abu_mentah, clahe)
       wajah_list = pengklasifikasi_wajah.detectMultiScale(
           abu_clahe, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
       )

       if pelacak.sedang_tampil_sukses(sekarang):
           status = f"{pelacak.nama_sukses} dikenali, kedip OK. Kunci dibuka."
       elif len(wajah_list) > 0:
           x, y, w, h = max(
               wajah_list, key=lambda kotak: kotak[2] * kotak[3]
           )
           potongan = cv2.resize(abu_clahe[y:y + h, x:x + w], (200, 200))
           label, confidence = pengenal.predict(potongan)

           if confidence < AMBANG_CONFIDENCE:
               nama = label_ke_nama.get(str(label), "Tidak dikenal")
               cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

               lolos, sisa, gagal_waktu = pelacak.perbarui(
                   abu_clahe, (x, y, w, h), pengklasifikasi_mata, nama
               )
               if lolos:
                   buka_kunci(hubungan)
                   if sekarang - terakhir_absen.get(nama, 0) > WAKTU_TUNGGU_ULANG:
                       catat_kehadiran(koneksi, nama)
                       terakhir_absen[nama] = sekarang
                   pelacak.tandai_sukses(nama, sekarang)
                   status = f"{nama} dikenali, kedip OK. Kunci dibuka."
               elif gagal_waktu:
                   status = "Liveness gagal. Foto atau wajah diam ditolak."
                   pelacak.reset()
               else:
                   status = (
                       f"{nama} dikenali. Silakan berkedip ({sisa:.1f} detik)."
                   )
           else:
               pelacak.reset()
               cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
               status = "Wajah tidak dikenal."
       else:
           pelacak.reset()
           status = "Menunggu wajah..."

       cv2.putText(
           frame,
           status,
           (10, 30),
           cv2.FONT_HERSHEY_SIMPLEX,
           0.7,
           (255, 255, 255),
           2,
       )
       cv2.imshow("Absensi dan Kunci", frame)

       if cv2.waitKey(1) & 0xFF == ord("q"):
           break

   kamera.release()
   cv2.destroyAllWindows()
   if hubungan is not None:
       hubungan.close()
   koneksi.close()
   print("Sistem berhenti.")


if __name__ == "__main__":
   main()
