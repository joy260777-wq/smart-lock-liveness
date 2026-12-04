# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import json
import os
import pickle
import cv2
import numpy as np

from inti_visi import (
    BERKAS_DB_WAJAH,
    BERKAS_LABEL,
    FOLDER_DATASET,
    ambil_detektor_yunet,
    ambil_pengenal_sface,
    ekstrak_fitur_dari_berkas,
)


def latih_model_sface():
    """Membangun database embedding SFace dari seluruh folder di dataset/."""
    if not os.path.isdir(FOLDER_DATASET):
        return "Folder dataset belum ada. Daftarkan wajah dulu."

    try:
        detektor_yunet = ambil_detektor_yunet(ambang_skor=0.5)
        pengenal_sf = ambil_pengenal_sface()
    except FileNotFoundError as e:
        return str(e)

    database = {}
    total_foto = 0

    for nama in sorted(os.listdir(FOLDER_DATASET)):
        folder_orang = os.path.join(FOLDER_DATASET, nama)
        if not os.path.isdir(folder_orang):
            continue
        daftar_fitur = []
        for berkas in sorted(os.listdir(folder_orang)):
            if not berkas.endswith(".jpg"):
                continue
            citra = cv2.imread(
                os.path.join(folder_orang, berkas), cv2.IMREAD_COLOR
            )
            if citra is None:
                continue
            fitur = ekstrak_fitur_dari_berkas(
                citra, detektor_yunet, pengenal_sf
            )
            daftar_fitur.append(fitur)

        if daftar_fitur:
            rata = np.mean(daftar_fitur, axis=0).astype(np.float32)
            norma = float(np.linalg.norm(rata))
            if norma > 0:
                rata = rata / norma
            database[nama] = {
                "fitur": daftar_fitur,
                "rata_rata": rata,
            }
            total_foto += len(daftar_fitur)

    if not database:
        return "Tidak ada foto di dataset."

    berkas_sementara = f"{BERKAS_DB_WAJAH}.tmp"
    with open(berkas_sementara, "wb") as f:
        pickle.dump(database, f)
    os.replace(berkas_sementara, BERKAS_DB_WAJAH)

    with open(BERKAS_LABEL, "w", encoding="utf-8") as f:
        json.dump(
            {str(i): nama for i, nama in enumerate(sorted(database))},
            f,
            indent=2,
        )

    return (
        f"Latihan SFace selesai: {total_foto} foto, "
        f"{len(database)} orang: {list(database)}."
    )


latih_model_lbph = latih_model_sface


def main():
    print(latih_model_sface())


if __name__ == "__main__":
    main()
