# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import os
import sqlite3
import time
import cv2

from inti_visi import (
    BAUD_SERIAL,
    BERKAS_DB,
    BERKAS_DB_WAJAH,
    INDEKS_KAMERA,
    KECERAHAN_KAMERA,
    LEBAR_KAMERA,
    MIN_FRAME_KONFIRMASI,
    PORT_SERIAL,
    TINGGI_KAMERA,
    WAKTU_TUNGGU_ULANG,
    PelacakLiveness,
    ambil_detektor_yunet,
    ambil_pengenal_sface,
    ambil_pengklasifikasi_mata,
    buat_clahe,
    deteksi_wajah_yunet,
    ekstrak_fitur_sface,
    muat_database_wajah_sface,
    pilih_wajah_terbesar_yunet,
    selaraskan_wajah_sface,
    sesuaikan_cahaya_otomatis,
    terapkan_clahe,
    verifikasi_wajah_sface,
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


def jalankan_loop():
    if not os.path.exists(BERKAS_DB_WAJAH):
        print("Database wajah SFace belum ada. Jalankan latih_model.py dulu.")
        return

    database_wajah = muat_database_wajah_sface()
    if not database_wajah:
        print("Database wajah SFace kosong. Daftarkan dan latih wajah dulu.")
        return

    detektor_yunet = ambil_detektor_yunet()
    pengenal_sf = ambil_pengenal_sface()
    pengklasifikasi_mata = ambil_pengklasifikasi_mata()
    clahe = buat_clahe()
    koneksi = siapkan_database()
    hubungan = hubungkan_arduino()

    kamera = cv2.VideoCapture(INDEKS_KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, LEBAR_KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, TINGGI_KAMERA)
    kamera.set(cv2.CAP_PROP_BRIGHTNESS, KECERAHAN_KAMERA / 100.0)
    if not kamera.isOpened():
        print("Kamera tidak bisa dibuka.")
        return

    pelacak = PelacakLiveness()
    terakhir_absen = {}
    kandidat_nama = None
    hitung_konfirmasi = 0

    print("Sistem YuNet + SFace berjalan. Tekan q untuk keluar.")
    while True:
        berhasil, frame = kamera.read()
        if not berhasil:
            break

        sekarang = time.time()
        frame_optimal = sesuaikan_cahaya_otomatis(frame)
        abu_mentah = cv2.cvtColor(frame_optimal, cv2.COLOR_BGR2GRAY)
        abu_clahe = terapkan_clahe(abu_mentah, clahe)
        tinggi_frame, lebar_frame = frame_optimal.shape[:2]

        if pelacak.sedang_tampil_sukses(sekarang):
            status = f"{pelacak.nama_sukses} dikenali, kedip OK. Kunci dibuka."
        else:
            wajah_list = deteksi_wajah_yunet(detektor_yunet, frame_optimal)
            face_row, kotak = pilih_wajah_terbesar_yunet(
                wajah_list, lebar_frame, tinggi_frame
            )
            if face_row is not None:
                x, y, w, h = kotak
                wajah_selaras = selaraskan_wajah_sface(
                    pengenal_sf, frame_optimal, face_row
                )
                fitur = ekstrak_fitur_sface(pengenal_sf, wajah_selaras)
                nama_cocok, _ = verifikasi_wajah_sface(
                    pengenal_sf,
                    fitur,
                    database_wajah,
                    nama_aktif=pelacak.nama_aktif,
                )

                if nama_cocok is not None:
                    if nama_cocok == kandidat_nama:
                        hitung_konfirmasi += 1
                    else:
                        kandidat_nama = nama_cocok
                        hitung_konfirmasi = 1

                    if (
                        pelacak.nama_aktif == nama_cocok
                        or hitung_konfirmasi >= MIN_FRAME_KONFIRMASI
                    ):
                        nama = nama_cocok
                        cv2.rectangle(
                            frame, (x, y), (x + w, y + h), (0, 255, 0), 2
                        )
                        lolos, sisa, gagal_waktu = pelacak.perbarui(
                            abu_clahe,
                            (x, y, w, h),
                            pengklasifikasi_mata,
                            nama,
                        )
                        if lolos:
                            buka_kunci(hubungan)
                            if (
                                sekarang - terakhir_absen.get(nama, 0)
                                > WAKTU_TUNGGU_ULANG
                            ):
                                catat_kehadiran(koneksi, nama)
                                terakhir_absen[nama] = sekarang
                            pelacak.tandai_sukses(nama, sekarang)
                            kandidat_nama = None
                            hitung_konfirmasi = 0
                            status = f"{nama} dikenali, kedip OK. Kunci dibuka."
                        elif gagal_waktu:
                            status = "Liveness gagal. Foto atau wajah diam ditolak."
                            pelacak.reset()
                            kandidat_nama = None
                            hitung_konfirmasi = 0
                        else:
                            status = (
                                f"{nama} dikenali. Silakan berkedip "
                                f"({sisa:.1f} detik)."
                            )
                    else:
                        cv2.rectangle(
                            frame, (x, y), (x + w, y + h), (0, 200, 255), 2
                        )
                        status = "Memverifikasi wajah..."
                else:
                    kandidat_nama = None
                    hitung_konfirmasi = 0
                    pelacak.reset()
                    cv2.rectangle(
                        frame, (x, y), (x + w, y + h), (0, 0, 255), 2
                    )
                    status = "Wajah tidak dikenal."
            else:
                kandidat_nama = None
                hitung_konfirmasi = 0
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
        cv2.imshow("Absensi dan Kunci (YuNet + SFace)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    kamera.release()
    cv2.destroyAllWindows()
    if hubungan is not None:
        hubungan.close()
    koneksi.close()
    print("Sistem berhenti.")


def main():
    jalankan_loop()


if __name__ == "__main__":
    main()
