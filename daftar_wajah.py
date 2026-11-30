import argparse
import os
import cv2

from inti_visi import FOLDER_DATASET, JUMLAH_FOTO, ambil_pengklasifikasi_wajah


def main():
   parser = argparse.ArgumentParser()
   parser.add_argument("--nama", required=True, help="Nama orang yang didaftarkan")
   args = parser.parse_args()

   folder = os.path.join(FOLDER_DATASET, args.nama)
   os.makedirs(folder, exist_ok=True)

   pengklasifikasi_wajah = ambil_pengklasifikasi_wajah()
   kamera = cv2.VideoCapture(0)
   if not kamera.isOpened():
       print("Kamera tidak bisa dibuka.")
       return

   sudah_ada = len([f for f in os.listdir(folder) if f.endswith(".jpg")])
   nomor = sudah_ada + 1
   print(f"Merekam wajah {args.nama}, mulai dari foto ke-{nomor}.")

   while nomor <= JUMLAH_FOTO:
       berhasil, frame = kamera.read()
       if not berhasil:
           break

       # Simpan grayscale mentah tanpa CLAHE agar CLAHE hanya dilakukan saat latih & kenali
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
   print(f"Selesai. Total foto {args.nama}: {nomor - 1}.")


if __name__ == "__main__":
   main()
