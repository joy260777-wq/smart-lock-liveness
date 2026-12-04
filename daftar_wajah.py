# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import argparse
import os
import time
import cv2

from inti_visi import (
    FOLDER_DATASET,
    INDEKS_KAMERA,
    JEDA_REKAM_FOTO,
    JUMLAH_FOTO,
    KECERAHAN_KAMERA,
    LEBAR_KAMERA,
    TINGGI_KAMERA,
    ambil_detektor_yunet,
    ambil_pengenal_sface,
    deteksi_wajah_yunet,
    nomor_foto_berikutnya,
    pilih_wajah_terbesar_yunet,
    selaraskan_wajah_sface,
    sesuaikan_cahaya_otomatis,
)


def daftar_wajah(nama):
    """Merekam foto wajah selaras (112x112 BGR) memakai YuNet dan SFace."""
    folder = os.path.join(FOLDER_DATASET, nama)
    os.makedirs(folder, exist_ok=True)

    detektor_yunet = ambil_detektor_yunet()
    pengenal_sf = ambil_pengenal_sface()
    kamera = cv2.VideoCapture(INDEKS_KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, LEBAR_KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, TINGGI_KAMERA)
    kamera.set(cv2.CAP_PROP_BRIGHTNESS, KECERAHAN_KAMERA / 100.0)
    if not kamera.isOpened():
        print("Kamera tidak bisa dibuka.")
        return

    terekam = 0
    terakhir_rekam = 0.0
    print(f"Merekam {JUMLAH_FOTO} foto wajah {nama} (YuNet + SFace)...")

    while terekam < JUMLAH_FOTO:
        berhasil, frame = kamera.read()
        if not berhasil:
            break

        sekarang = time.time()
        frame_optimal = sesuaikan_cahaya_otomatis(frame)
        tinggi_frame, lebar_frame = frame_optimal.shape[:2]
        wajah_list = deteksi_wajah_yunet(detektor_yunet, frame_optimal)
        face_row, kotak = pilih_wajah_terbesar_yunet(
            wajah_list, lebar_frame, tinggi_frame
        )

        if face_row is not None:
            x, y, w, h = kotak
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if sekarang - terakhir_rekam >= JEDA_REKAM_FOTO:
                wajah_selaras = selaraskan_wajah_sface(
                    pengenal_sf, frame_optimal, face_row
                )
                nomor = nomor_foto_berikutnya(folder)
                cv2.imwrite(
                    os.path.join(folder, f"foto_{nomor:03d}.jpg"),
                    wajah_selaras,
                )
                terekam += 1
                terakhir_rekam = sekarang

        cv2.putText(
            frame,
            f"Foto: {terekam}/{JUMLAH_FOTO}",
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
    print(f"Selesai. Foto baru {nama}: {terekam}/{JUMLAH_FOTO}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nama", required=True, help="Nama orang yang didaftarkan"
    )
    args = parser.parse_args()
    daftar_wajah(args.nama.strip())


if __name__ == "__main__":
    main()
