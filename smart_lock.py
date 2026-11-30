import json
import os
import sqlite3
import time
import cv2

from absensi_kunci import catat_kehadiran, hubungkan_arduino, siapkan_database
from inti_visi import (
   AMBANG_CONFIDENCE,
   BERKAS_LABEL,
   BERKAS_MODEL,
   FOLDER_DATASET,
   JUMLAH_FOTO,
   WAKTU_TUNGGU_ULANG,
   PelacakLiveness,
   ambil_pengklasifikasi_mata,
   ambil_pengklasifikasi_wajah,
   buat_clahe,
   terapkan_clahe,
)
from latih_model import latih_model_lbph


def daftar_wajah(nama):
   """Merekam foto wajah mentah (tanpa CLAHE) untuk dataset LBPH."""
   folder = os.path.join(FOLDER_DATASET, nama)
   os.makedirs(folder, exist_ok=True)

   pengklasifikasi_wajah = ambil_pengklasifikasi_wajah()
   kamera = cv2.VideoCapture(0)
   if not kamera.isOpened():
       print("Kamera tidak bisa dibuka.")
       return

   sudah_ada = len([f for f in os.listdir(folder) if f.endswith(".jpg")])
   nomor = sudah_ada + 1
   print(f"Merekam wajah {nama}, mulai dari foto ke-{nomor}.")

   while nomor <= JUMLAH_FOTO:
       berhasil, frame = kamera.read()
       if not berhasil:
           break

       abu_mentah = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
       wajah_list = pengklasifikasi_wajah.detectMultiScale(
           abu_mentah, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
       )

       for (x, y, w, h) in wajah_list:
           cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
           potongan = cv2.resize(abu_mentah[y:y + h, x:x + w], (200, 200))
           cv2.imwrite(os.path.join(folder, f"foto_{nomor:03d}.jpg"), potongan)
           nomor += 1
           break

       cv2.putText(
           frame,
           f"Foto: {min(nomor - 1, JUMLAH_FOTO)}/{JUMLAH_FOTO}",
           (10, 30),
           cv2.FONT_HERSHEY_SIMPLEX,
           0.8,
           (0, 255, 0),
           2,
       )
       cv2.imshow("Pendaftaran Wajah (q untuk keluar)", frame)

       if cv2.waitKey(1) & 0xFF == ord("q"):
           break

   kamera.release()
   cv2.destroyAllWindows()
   print(f"Selesai. Total foto {nama}: {nomor - 1}.")


def jalankan_sistem():
   """Program utama: deteksi, kenali, liveness, kunci, catat."""
   if not os.path.exists(BERKAS_MODEL) or not os.path.exists(BERKAS_LABEL):
       print("Model belum dilatih. Pilih menu 2 dulu.")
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
                   if hubungan is None:
                       print("SIMULASI: kunci dibuka.")
                   else:
                       hubungan.write(b"OPEN\n")
                       balasan = hubungan.readline().decode(
                           "utf-8", errors="ignore"
                       ).strip()
                       print(f"Perintah OPEN dikirim. Balasan: {balasan or '-'}")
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


def tampilkan_menu():
   print()
   print("Absensi dan Kunci Ruangan Anti Foto (Liveness)")
   print("1. Daftar wajah")
   print("2. Latih model")
   print("3. Jalankan sistem")
   print("0. Keluar")


def main():
   while True:
       tampilkan_menu()
       pilihan = input("Pilih menu (0-3): ").strip()
       if pilihan == "1":
           nama = input("Nama orang yang didaftarkan: ").strip()
           if nama:
               daftar_wajah(nama)
           else:
               print("Nama tidak boleh kosong.")
       elif pilihan == "2":
           print(latih_model_lbph())
       elif pilihan == "3":
           jalankan_sistem()
       elif pilihan == "0":
           print("Selesai.")
           break
       else:
           print("Pilihan tidak dikenal.")


if __name__ == "__main__":
   main()
