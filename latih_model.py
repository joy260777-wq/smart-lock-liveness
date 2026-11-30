import json
import os
import cv2
import numpy as np

from inti_visi import (
   BERKAS_LABEL,
   BERKAS_MODEL,
   FOLDER_DATASET,
   buat_clahe,
   terapkan_clahe,
)


def latih_model_lbph():
   if not os.path.isdir(FOLDER_DATASET):
       return "Folder dataset belum ada. Daftarkan wajah dulu."

   pengenal = cv2.face.LBPHFaceRecognizer_create()
   clahe = buat_clahe()

   daftar_wajah = []
   daftar_label = []
   nama_ke_label = {}
   label_berikutnya = 0

   for nama in sorted(os.listdir(FOLDER_DATASET)):
       folder_orang = os.path.join(FOLDER_DATASET, nama)
       if not os.path.isdir(folder_orang):
           continue
       nama_ke_label[nama] = label_berikutnya
       for berkas in sorted(os.listdir(folder_orang)):
           if not berkas.endswith(".jpg"):
               continue
           citra = cv2.imread(
               os.path.join(folder_orang, berkas), cv2.IMREAD_GRAYSCALE
           )
           if citra is None:
               continue
           citra = terapkan_clahe(citra, clahe)
           daftar_wajah.append(citra)
           daftar_label.append(label_berikutnya)
       label_berikutnya += 1

   if not daftar_wajah:
       return "Tidak ada foto di dataset."

   pengenal.train(daftar_wajah, np.array(daftar_label))
   pengenal.save(BERKAS_MODEL)
   with open(BERKAS_LABEL, "w") as f:
       json.dump({str(v): k for k, v in nama_ke_label.items()}, f, indent=2)

   return (
       f"Latihan selesai: {len(daftar_wajah)} foto, "
       f"{len(nama_ke_label)} orang: {list(nama_ke_label)}."
   )


def main():
   print(latih_model_lbph())


if __name__ == "__main__":
   main()
