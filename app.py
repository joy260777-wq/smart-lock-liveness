import json
import os
import sqlite3
import threading
import time
import cv2
from flask import Flask, Response, jsonify, render_template_string, request

from inti_visi import (
    BAUD_SERIAL,
    BERKAS_DB,
    BERKAS_DB_WAJAH,
    FOLDER_DATASET,
    INDEKS_KAMERA,
    JEDA_REKAM_FOTO,
    JUMLAH_FOTO,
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
    nomor_foto_berikutnya,
    pilih_wajah_terbesar_yunet,
    selaraskan_wajah_sface,
    sesuaikan_cahaya_otomatis,
    simpan_setingan_kamera_ke_berkas,
    terapkan_clahe,
    verifikasi_wajah_sface,
)
from latih_model import latih_model_sface

app = Flask(__name__)


class StatusSistem:
    def __init__(self):
        self.kunci = threading.Lock()
        self.frame_jpg = None
        self.teks = "Menunggu wajah..."
        self.badge_tipe = "menunggu"  # menunggu | dikenali | terbuka | ditolak
        self.badge_label = "MENUNGGU"
        self.nama = "-"
        self.mode = "jalan"
        self.daftar_nama = ""
        self.daftar_hitung = 0
        self.latih_pesan = ""
        self.aksi_pesan = ""
        self.arduino = False
        self.waktu_mulai_sesi = time.strftime("%Y-%m-%d %H:%M:%S")
        self.tercatat_sesi = set()
        self.terakhir_absen = {}
        self.pelacak = PelacakLiveness()
        self.reset_pelacak_diminta = False
        self.indeks_kamera = INDEKS_KAMERA
        self.lebar_kamera = LEBAR_KAMERA
        self.tinggi_kamera = TINGGI_KAMERA
        self.kecerahan_kamera = KECERAHAN_KAMERA
        self.kamera_perlu_muat_ulang = False


status = StatusSistem()
arduino_bersama = {
    "hubungan": None,
    "kunci": threading.Lock(),
    "percobaan_terakhir": 0.0,
}


def siapkan_database():
    koneksi = sqlite3.connect(BERKAS_DB)
    koneksi.execute(
        "CREATE TABLE IF NOT EXISTS absensi "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, "
        " nama TEXT, waktu TEXT, status TEXT)"
    )
    koneksi.commit()
    koneksi.close()


def catat_kehadiran(nama):
    koneksi = sqlite3.connect(BERKAS_DB)
    waktu = time.strftime("%Y-%m-%d %H:%M:%S")
    koneksi.execute(
        "INSERT INTO absensi (nama, waktu, status) VALUES (?, ?, ?)",
        (nama, waktu, "HADIR"),
    )
    koneksi.commit()
    koneksi.close()
    print(f"Tercatat: {nama} pada {waktu}.")


def hapus_semua_log():
    koneksi = sqlite3.connect(BERKAS_DB)
    koneksi.execute("DELETE FROM absensi")
    try:
        koneksi.execute("DELETE FROM sqlite_sequence WHERE name='absensi'")
    except sqlite3.OperationalError:
        pass
    koneksi.commit()
    koneksi.close()


def reset_sesi_internal():
    waktu_baru = time.strftime("%Y-%m-%d %H:%M:%S")
    with status.kunci:
        status.waktu_mulai_sesi = waktu_baru
        status.tercatat_sesi = set()
        status.terakhir_absen.clear()
        status.pelacak.reset(hapus_sukses=True)
        status.reset_pelacak_diminta = True
    return waktu_baru


def buka_serial():
    try:
        import serial

        hubungan = serial.Serial(PORT_SERIAL, BAUD_SERIAL, timeout=1)
        time.sleep(2)
        print(f"Arduino tersambung di {PORT_SERIAL}.")
        return hubungan
    except Exception as e:
        print(f"Arduino tidak tersambung ({e}). Jalan mode simulasi.")
        return None


def sinkronkan_arduino(paksa=False):
    """Memeriksa dan menyambungkan ulang Arduino jika kabel dipasang/dicabut."""
    sekarang = time.time()
    with arduino_bersama["kunci"]:
        hubungan = arduino_bersama["hubungan"]
        if hubungan is not None:
            try:
                if not hubungan.is_open:
                    hubungan.close()
                    arduino_bersama["hubungan"] = None
                    hubungan = None
            except Exception:
                try:
                    hubungan.close()
                except Exception:
                    pass
                arduino_bersama["hubungan"] = None
                hubungan = None

        if hubungan is None and (
            paksa or (sekarang - arduino_bersama["percobaan_terakhir"] >= 3.0)
        ):
            arduino_bersama["percobaan_terakhir"] = sekarang
            hubungan = buka_serial()
            arduino_bersama["hubungan"] = hubungan

        tersambung = hubungan is not None

    with status.kunci:
        status.arduino = tersambung
    return tersambung


def kirim_perintah_buka():
    sinkronkan_arduino(paksa=False)
    with arduino_bersama["kunci"]:
        hubungan = arduino_bersama["hubungan"]
        if hubungan is None:
            return "SIMULASI: kunci dibuka (Arduino belum tersambung)."
        try:
            hubungan.write(b"OPEN\n")
            balasan = hubungan.readline().decode("utf-8", errors="ignore").strip()
            if balasan:
                return f"Arduino membalas: {balasan}"
            return "Perintah OPEN dikirim ke Arduino."
        except Exception as e:
            try:
                hubungan.close()
            except Exception:
                pass
            arduino_bersama["hubungan"] = None
            with status.kunci:
                status.arduino = False
            return f"Koneksi serial terputus ({e}). Kembali ke mode simulasi."


def muat_model():
    try:
        detektor_yunet = ambil_detektor_yunet()
        pengenal_sf = ambil_pengenal_sface()
    except FileNotFoundError as e:
        print(f"Model ONNX belum tersedia: {e}")
        return None, None, {}
    database_wajah = muat_database_wajah_sface()
    return detektor_yunet, pengenal_sf, database_wajah


def buka_kamera(indeks, lebar, tinggi, kecerahan):
    kamera = cv2.VideoCapture(indeks)
    if not kamera.isOpened():
        kamera.release()
        return None
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
    kamera.set(cv2.CAP_PROP_BRIGHTNESS, kecerahan / 100.0)
    return kamera


def loop_visi():
    pengklasifikasi_mata = ambil_pengklasifikasi_mata()
    clahe = buat_clahe()
    siapkan_database()
    sinkronkan_arduino(paksa=True)

    detektor_yunet, pengenal_sf, database_wajah = muat_model()
    waktu_model = (
        os.path.getmtime(BERKAS_DB_WAJAH)
        if os.path.exists(BERKAS_DB_WAJAH)
        else 0
    )

    with status.kunci:
        indeks_aktif = status.indeks_kamera
        lebar_aktif = status.lebar_kamera
        tinggi_aktif = status.tinggi_kamera
        kecerahan_aktif = status.kecerahan_kamera
        status.kamera_perlu_muat_ulang = False

    kamera = buka_kamera(
        indeks_aktif, lebar_aktif, tinggi_aktif, kecerahan_aktif
    )
    terakhir_coba_kamera = time.time()

    pelacak = status.pelacak
    kandidat_nama = None
    hitung_konfirmasi = 0
    terakhir_rekam = 0.0

    while True:
        sekarang = time.time()
        with status.kunci:
            perlu_muat_ulang = status.kamera_perlu_muat_ulang
            if perlu_muat_ulang:
                status.kamera_perlu_muat_ulang = False
                indeks_aktif = status.indeks_kamera
                lebar_aktif = status.lebar_kamera
                tinggi_aktif = status.tinggi_kamera
                kecerahan_aktif = status.kecerahan_kamera
            reset_pelacak = status.reset_pelacak_diminta
            if reset_pelacak:
                status.reset_pelacak_diminta = False

        if perlu_muat_ulang:
            if kamera is not None:
                kamera.release()
            kamera = buka_kamera(
                indeks_aktif, lebar_aktif, tinggi_aktif, kecerahan_aktif
            )
            terakhir_coba_kamera = sekarang
            if kamera is None:
                with status.kunci:
                    status.frame_jpg = None

        if reset_pelacak:
            kandidat_nama = None
            hitung_konfirmasi = 0
            pelacak.reset(hapus_sukses=True)

        if kamera is None:
            with status.kunci:
                status.teks = (
                    f"Kamera {indeks_aktif} tidak bisa dibuka. "
                    "Coba pilih kamera lain di Setingan Kamera."
                )
                status.badge_tipe = "ditolak"
                status.badge_label = "KAMERA GAGAL"
                status.nama = "-"
            if sekarang - terakhir_coba_kamera >= 5.0:
                kamera = buka_kamera(
                    indeks_aktif, lebar_aktif, tinggi_aktif, kecerahan_aktif
                )
                terakhir_coba_kamera = sekarang
            time.sleep(0.2)
            continue

        berhasil, frame = kamera.read()
        if not berhasil:
            time.sleep(0.1)
            continue

        sinkronkan_arduino(paksa=False)

        if detektor_yunet is None or pengenal_sf is None:
            detektor_yunet, pengenal_sf, database_wajah = muat_model()
            waktu_model = (
                os.path.getmtime(BERKAS_DB_WAJAH)
                if os.path.exists(BERKAS_DB_WAJAH)
                else 0
            )
        elif os.path.exists(BERKAS_DB_WAJAH):
            waktu_baru = os.path.getmtime(BERKAS_DB_WAJAH)
            if waktu_baru != waktu_model:
                database_wajah = muat_database_wajah_sface()
                waktu_model = waktu_baru

        frame_optimal = sesuaikan_cahaya_otomatis(frame)
        abu_mentah = cv2.cvtColor(frame_optimal, cv2.COLOR_BGR2GRAY)
        abu_clahe = terapkan_clahe(abu_mentah, clahe)
        tinggi_frame, lebar_frame = frame_optimal.shape[:2]

        with status.kunci:
            mode = status.mode
            daftar_nama = status.daftar_nama

        teks = "Menunggu wajah..."
        badge_tipe = "menunggu"
        badge_label = "MENUNGGU"
        nama_saat_ini = "-"

        if detektor_yunet is None or pengenal_sf is None:
            teks = "Model YuNet/SFace belum tersedia."
            badge_tipe = "ditolak"
            badge_label = "MODEL HILANG"
        elif mode == "daftar":
            kandidat_nama = None
            hitung_konfirmasi = 0
            wajah_list = deteksi_wajah_yunet(detektor_yunet, frame_optimal)
            face_row, kotak = pilih_wajah_terbesar_yunet(
                wajah_list, lebar_frame, tinggi_frame
            )
            with status.kunci:
                hitung_sekarang = status.daftar_hitung
            badge_tipe = "menunggu"
            badge_label = "DAFTAR WAJAH"
            if face_row is not None:
                x, y, w, h = kotak
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 165, 0), 2)
                if sekarang - terakhir_rekam >= JEDA_REKAM_FOTO:
                    wajah_selaras = selaraskan_wajah_sface(
                        pengenal_sf, frame_optimal, face_row
                    )
                    folder = os.path.join(FOLDER_DATASET, daftar_nama)
                    os.makedirs(folder, exist_ok=True)
                    nomor_berkas = nomor_foto_berikutnya(folder)
                    cv2.imwrite(
                        os.path.join(folder, f"foto_{nomor_berkas:03d}.jpg"),
                        wajah_selaras,
                    )
                    terakhir_rekam = sekarang
                    with status.kunci:
                        status.daftar_hitung += 1
                        hitung_sekarang = status.daftar_hitung
                teks = f"Merekam {daftar_nama}: {hitung_sekarang}/{JUMLAH_FOTO} foto"
                if hitung_sekarang >= JUMLAH_FOTO:
                    with status.kunci:
                        status.mode = "jalan"
                        status.latih_pesan = (
                            f"Pendaftaran {daftar_nama} selesai ({JUMLAH_FOTO}/{JUMLAH_FOTO} foto). "
                            "Klik Latih Model."
                        )
            else:
                teks = (
                    f"Arahkan wajah untuk {daftar_nama}: "
                    f"{hitung_sekarang}/{JUMLAH_FOTO} foto"
                )
        elif pelacak.sedang_tampil_sukses(sekarang):
            nama_saat_ini = pelacak.nama_sukses
            teks = f"{pelacak.nama_sukses} dikenali, kedip OK. Kunci terbuka."
            badge_tipe = "terbuka"
            badge_label = "TERBUKA"
        else:
            wajah_list = deteksi_wajah_yunet(detektor_yunet, frame_optimal)
            face_row, kotak = pilih_wajah_terbesar_yunet(
                wajah_list, lebar_frame, tinggi_frame
            )
            if face_row is not None:
                x, y, w, h = kotak
                if database_wajah:
                    wajah_selaras = selaraskan_wajah_sface(
                        pengenal_sf, frame_optimal, face_row
                    )
                    fitur = ekstrak_fitur_sface(pengenal_sf, wajah_selaras)
                    nama_cocok, skor_kemiripan = verifikasi_wajah_sface(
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
                            nama_saat_ini = nama
                            cv2.rectangle(
                                frame, (x, y), (x + w, y + h), (0, 255, 0), 2
                            )
                            lolos, sisa, gagal_waktu = pelacak.perbarui(
                                abu_clahe, (x, y, w, h), pengklasifikasi_mata, nama
                            )
                            if lolos:
                                kirim_perintah_buka()
                                with status.kunci:
                                    sudah_hadir_sesi = nama in status.tercatat_sesi
                                    lewat_cooldown = (
                                        sekarang - status.terakhir_absen.get(nama, 0)
                                        > WAKTU_TUNGGU_ULANG
                                    )
                                    perlu_catat = (not sudah_hadir_sesi) and lewat_cooldown
                                    if perlu_catat:
                                        status.tercatat_sesi.add(nama)
                                        status.terakhir_absen[nama] = sekarang
                                if perlu_catat:
                                    catat_kehadiran(nama)
                                pelacak.tandai_sukses(nama, sekarang)
                                kandidat_nama = None
                                hitung_konfirmasi = 0
                                if sudah_hadir_sesi:
                                    teks = (
                                        f"{nama} dikenali, kedip OK. Kunci terbuka "
                                        "(sudah tercatat di sesi ini)."
                                    )
                                else:
                                    teks = f"{nama} dikenali, kedip OK. Kunci terbuka."
                                badge_tipe = "terbuka"
                                badge_label = "TERBUKA"
                            elif gagal_waktu:
                                teks = "Liveness gagal. Foto atau wajah diam ditolak."
                                badge_tipe = "ditolak"
                                badge_label = "DITOLAK"
                                pelacak.reset()
                                kandidat_nama = None
                                hitung_konfirmasi = 0
                            else:
                                teks = (
                                    f"{nama} dikenali. Silakan berkedip "
                                    f"({sisa:.1f} detik)."
                                )
                                badge_tipe = "dikenali"
                                badge_label = f"MENUNGGU KEDIP ({sisa:.1f}s)"
                        else:
                            cv2.rectangle(
                                frame, (x, y), (x + w, y + h), (0, 200, 255), 2
                            )
                            teks = "Memverifikasi wajah..."
                            badge_tipe = "menunggu"
                            badge_label = "MEMVERIFIKASI"
                    else:
                        kandidat_nama = None
                        hitung_konfirmasi = 0
                        pelacak.reset()
                        cv2.rectangle(
                            frame, (x, y), (x + w, y + h), (0, 0, 255), 2
                        )
                        teks = "Wajah tidak dikenal."
                        badge_tipe = "ditolak"
                        badge_label = "DITOLAK"
                else:
                    cv2.rectangle(
                        frame, (x, y), (x + w, y + h), (255, 165, 0), 2
                    )
                    teks = "Model belum dilatih. Daftarkan wajah lalu latih."
                    badge_label = "BELUM DILATIH"
            else:
                kandidat_nama = None
                hitung_konfirmasi = 0
                pelacak.reset()

        cv2.putText(
            frame,
            teks,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        sukses, jpg = cv2.imencode(".jpg", frame)
        if sukses:
            with status.kunci:
                status.frame_jpg = jpg.tobytes()
                status.teks = teks
                status.badge_tipe = badge_tipe
                status.badge_label = badge_label
                status.nama = nama_saat_ini
        time.sleep(0.03)


HALAMAN = """
<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Smart Lock Liveness — Anime Neobrutalisme</title>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: "Arial Black", Impact, "Trebuchet MS", sans-serif;
    background-color: #f6eedc;
    color: #111111;
    margin: 0;
    padding: 12px 16px;
  }
  .bungkus {
    max-width: 1240px;
    width: 100%;
    margin: 0 auto;
  }
  .header-neo {
    background-color: #b794f4;
    border: 3px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    padding: 10px 16px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .header-kiri {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  h1 {
    font-size: 20px;
    margin: 0 0 3px 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #111111;
  }
  p.sub {
    margin: 0;
    font-size: 12px;
    font-weight: bold;
    color: #111111;
  }
  .header-meta {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .chip-neo {
    border: 2.5px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 900;
    text-transform: uppercase;
    background-color: #fff8e7;
    color: #111111;
  }
  .chip-biru { background-color: #63b3ed; }
  .chip-oranye { background-color: #ff9f43; }

  .grid-utama {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: 14px;
    align-items: stretch;
  }
  @media (max-width: 920px) {
    .grid-utama { grid-template-columns: 1fr; }
  }
  .kolom {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }

  .kartu {
    border: 3px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    padding: 14px;
    background-color: #fff8e7;
  }
  .kartu-biru { background-color: #63b3ed; }
  .kartu-ungu { background-color: #b794f4; }
  .kartu-oranye { background-color: #ff9f43; }
  .kartu-krem { background-color: #fff8e7; }

  .kartu h2 {
    margin: 0 0 10px 0;
    font-size: 15px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    border-bottom: 2.5px solid #111111;
    padding-bottom: 5px;
    color: #111111;
  }

  .bingkai-video {
    border: 3px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    background-color: #111111;
    overflow: hidden;
  }
  .bingkai-video img {
    width: 100%;
    max-height: 420px;
    object-fit: contain;
    display: block;
    background-color: #111111;
  }

  .baris-status {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 10px 0 6px 0;
    flex-wrap: wrap;
  }
  .badge {
    border: 2.5px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 900;
    text-transform: uppercase;
    color: #111111;
  }
  .badge-menunggu { background-color: #fff8e7; }
  .badge-dikenali { background-color: #ff9f43; }
  .badge-terbuka { background-color: #68d391; }
  .badge-ditolak { background-color: #fc8181; }

  #status {
    font-size: 15px;
    font-weight: 900;
    color: #111111;
  }
  .info-baris {
    font-size: 13px;
    font-weight: bold;
    color: #111111;
    line-height: 1.5;
  }

  .form-baris {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
  }
  input[type="text"] {
    flex: 1;
    min-width: 140px;
    font-family: "Arial Black", "Trebuchet MS", sans-serif;
    font-size: 13px;
    padding: 8px 10px;
    border: 2.5px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    background-color: #fff8e7;
    color: #111111;
  }
  select {
    font-family: "Arial Black", "Trebuchet MS", sans-serif;
    font-size: 13px;
    padding: 8px 10px;
    border: 2.5px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    background-color: #fff8e7;
    color: #111111;
  }
  input[type="range"] {
    accent-color: #111111;
    cursor: pointer;
    vertical-align: middle;
  }

  button {
    font-family: "Arial Black", Impact, "Trebuchet MS", sans-serif;
    font-size: 12px;
    text-transform: uppercase;
    padding: 8px 12px;
    border: 2.5px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    background-color: #63b3ed;
    color: #111111;
    cursor: pointer;
    transition: transform 0.05s ease;
  }
  button:hover {
    background-color: #ff9f43;
  }
  button:active {
    transform: translate(2px, 2px);
    box-shadow: 2px 2px 0px #111111;
  }
  .btn-ungu { background-color: #b794f4; }
  .btn-oranye { background-color: #ff9f43; }
  .btn-krem { background-color: #fff8e7; }

  .setingan-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 10px;
  }
  @media (max-width: 600px) {
    .setingan-grid { grid-template-columns: 1fr; }
  }
  .field-neo {
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 13px;
    font-weight: 900;
  }
  .catatan-kecil {
    font-size: 12px;
    font-weight: bold;
    margin-top: 8px;
    color: #111111;
  }

  .kartu-log {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 220px;
  }
  .kartu-kepala {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin: 0 0 10px 0;
    border-bottom: 2.5px solid #111111;
    padding-bottom: 6px;
  }
  .kartu-kepala h2 {
    margin: 0;
    border-bottom: none;
    padding-bottom: 0;
  }
  .btn-kecil {
    font-size: 11px;
    padding: 5px 10px;
    white-space: nowrap;
  }

  .tabel-bungkus {
    flex: 1;
    min-height: 150px;
    max-height: 350px;
    overflow-y: auto;
    overflow-x: auto;
    border: 2.5px solid #111111;
    box-shadow: 4px 4px 0px #111111;
    background-color: #fff8e7;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    font-size: 12px;
  }
  th, td {
    text-align: left;
    padding: 7px 9px;
    border-bottom: 2px solid #111111;
    color: #111111;
    vertical-align: middle;
  }
  thead th {
    position: sticky;
    top: 0;
    z-index: 1;
    background-color: #b794f4;
    font-weight: 900;
    text-transform: uppercase;
    border-bottom: 2.5px solid #111111;
  }
  .col-nama { width: 34%; }
  .col-waktu { width: 46%; }
  .col-status { width: 20%; text-align: center; }
  td.sel-nama {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  td.sel-waktu {
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  td.sel-status {
    text-align: center;
    white-space: nowrap;
  }
  .log-kosong {
    text-align: center;
    padding: 20px 10px;
    font-weight: 900;
    color: #111111;
  }
  tr:last-child td {
    border-bottom: none;
  }

  .pesan-kotak {
    margin-top: 10px;
    padding: 8px 10px;
    border: 2px solid #111111;
    background-color: #fff8e7;
    font-size: 12px;
    font-weight: 900;
    color: #111111;
  }
  .pesan-kotak:empty {
    display: none;
  }
</style>
</head>
<body>
<div class="bungkus">

  <header class="header-neo">
    <div class="header-kiri">
      <div>
        <h1>Absensi &amp; Kunci Ruangan Anti Foto</h1>
        <p class="sub">Pengenalan Wajah YuNet + SFace + Deteksi Kedip Liveness &middot; Sesi Mulai: <span id="jam-sesi">-</span></p>
      </div>
    </div>
    <div class="header-meta">
      <span class="chip-neo chip-biru">Arduino: <span id="arduino">?</span></span>
      <span class="chip-neo chip-oranye">Mode: <span id="mode">jalan</span></span>
      <span class="chip-neo">Rekam: <span id="progres">0/30 foto</span></span>
    </div>
  </header>

  <div class="grid-utama">
    <div class="kolom">
      <section class="kartu kartu-biru">
        <h2>Kamera Langsung &amp; Status Liveness</h2>
        <div class="bingkai-video">
          <img id="kamera-stream" src="/video_feed" alt="Video live">
        </div>
        <div class="baris-status">
          <span id="badge" class="badge badge-menunggu">MENUNGGU</span>
          <span id="status">Memuat...</span>
        </div>
        <div class="info-baris">
          Wajah Terdeteksi: <span id="nama-wajah">-</span> &middot;
          Mulai Sesi: <span id="jam-sesi-detail">-</span>
        </div>
      </section>

      <section class="kartu kartu-krem">
        <h2>Setingan Kamera</h2>
        <div class="setingan-grid">
          <div class="field-neo">
            <label for="kamera-indeks">Pilih Kamera</label>
            <select id="kamera-indeks" onchange="simpanSetinganKamera()">
              <option value="0">Kamera 0</option>
              <option value="1">Kamera 1</option>
              <option value="2">Kamera 2</option>
            </select>
          </div>
          <div class="field-neo">
            <label for="kamera-resolusi">Resolusi</label>
            <select id="kamera-resolusi" onchange="simpanSetinganKamera()">
              <option value="640x480">640x480</option>
              <option value="1280x720">1280x720</option>
            </select>
          </div>
        </div>
        <div class="field-neo">
          <label for="kamera-kecerahan">Kecerahan: <span id="nilai-kecerahan">50</span> / 100</label>
          <input id="kamera-kecerahan" type="range" min="0" max="100" value="50"
                 oninput="updateLabelKecerahan()" onchange="simpanSetinganKamera()">
        </div>
        <div class="catatan-kecil" id="info-setingan-kamera">
          Setingan tersimpan ke inti_visi.py dan langsung diterapkan ke kamera (tetap tersimpan saat restart app.py).
        </div>
      </section>
    </div>

    <div class="kolom">
      <section class="kartu kartu-ungu">
        <h2>Daftar Wajah</h2>
        <div class="form-baris">
          <input id="nama" type="text" placeholder="Nama orang">
          <button class="btn-oranye" onclick="daftar()">Mulai Rekam (30 foto)</button>
        </div>
        <div id="pesan" class="pesan-kotak"></div>
      </section>

      <section class="kartu kartu-oranye">
        <h2>Latih Model &amp; Buka Kunci Uji Servo</h2>
        <div class="form-baris">
          <button class="btn-ungu" onclick="latih()">Latih Model</button>
          <button class="btn-krem" onclick="buka()">Buka Kunci Uji Servo</button>
          <button class="btn-krem" onclick="resetSesi()">Reset Sesi</button>
        </div>
        <div id="balasan-aksi" class="pesan-kotak"></div>
      </section>

      <section class="kartu kartu-krem kartu-log">
        <div class="kartu-kepala">
          <h2>Log Kehadiran</h2>
          <button class="btn-oranye btn-kecil" onclick="hapusLogKehadiran()">Hapus Log Kehadiran</button>
        </div>
        <div class="tabel-bungkus">
          <table>
            <colgroup>
              <col class="col-nama">
              <col class="col-waktu">
              <col class="col-status">
            </colgroup>
            <thead>
              <tr><th>Nama</th><th>Waktu</th><th class="col-status">Status</th></tr>
            </thead>
            <tbody id="log"></tbody>
          </table>
        </div>
        <div id="pesan-log" class="pesan-kotak"></div>
      </section>
    </div>
  </div>

</div>

<script>
const KUNCI_SETINGAN_KAMERA = "ppvr_setingan_kamera_v2";
let terakhirFrameBerubah = Date.now();
let cekMacetTimer = null;

async function muatSetinganKameraAwal() {
  try {
    const r = await fetch("/api/setingan_kamera");
    if (r.ok) {
      const cfg = await r.json();
      if (cfg.indeks !== undefined) {
        document.getElementById("kamera-indeks").value = String(cfg.indeks);
      }
      if (cfg.resolusi) {
        document.getElementById("kamera-resolusi").value = cfg.resolusi;
      }
      if (cfg.kecerahan !== undefined) {
        document.getElementById("kamera-kecerahan").value = String(cfg.kecerahan);
      }
      updateLabelKecerahan();
      return;
    }
  } catch (e) {}

  const tersimpan = localStorage.getItem(KUNCI_SETINGAN_KAMERA);
  if (tersimpan) {
    try {
      const cfg = JSON.parse(tersimpan);
      if (cfg.indeks !== undefined) {
        document.getElementById("kamera-indeks").value = String(cfg.indeks);
      }
      if (cfg.resolusi) {
        document.getElementById("kamera-resolusi").value = cfg.resolusi;
      }
      if (cfg.kecerahan !== undefined) {
        document.getElementById("kamera-kecerahan").value = String(cfg.kecerahan);
      }
    } catch (e) {}
  }
  updateLabelKecerahan();
}

function updateLabelKecerahan() {
  const val = document.getElementById("kamera-kecerahan").value;
  document.getElementById("nilai-kecerahan").textContent = val;
}

async function simpanSetinganKamera() {
  const indeks = parseInt(document.getElementById("kamera-indeks").value, 10);
  const resolusi = document.getElementById("kamera-resolusi").value;
  const kecerahan = parseInt(document.getElementById("kamera-kecerahan").value, 10);
  updateLabelKecerahan();
  localStorage.setItem(
    KUNCI_SETINGAN_KAMERA,
    JSON.stringify({ indeks, resolusi, kecerahan })
  );
  const infoEl = document.getElementById("info-setingan-kamera");
  infoEl.textContent = "Menyimpan dan memuat ulang kamera...";
  try {
    const r = await fetch("/api/setingan_kamera", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ indeks, resolusi, kecerahan })
    });
    const d = await r.json();
    infoEl.textContent =
      d.pesan || `Tersimpan (${indeks}, ${resolusi}, kecerahan ${kecerahan}).`;
    if (r.ok) {
      setTimeout(muatUlangStreamKamera, 600);
    }
  } catch (e) {
    infoEl.textContent =
      `Gagal menghubungi server. Tersimpan lokal (${indeks}, ${resolusi}, kecerahan ${kecerahan}).`;
  }
}

function muatUlangStreamKamera() {
  const img = document.getElementById("kamera-stream");
  if (!img) return;
  terakhirFrameBerubah = Date.now();
  img.src = "/video_feed?t=" + Date.now();
}

function pasangPemulihanStreamKamera() {
  const img = document.getElementById("kamera-stream");
  if (!img) return;

  img.addEventListener("load", function() {
    terakhirFrameBerubah = Date.now();
  });

  img.addEventListener("error", function() {
    setTimeout(muatUlangStreamKamera, 500);
  });

  if (cekMacetTimer) clearInterval(cekMacetTimer);
  cekMacetTimer = setInterval(function() {
    const selisih = Date.now() - terakhirFrameBerubah;
    if (selisih > 4000 || img.complete === false || img.naturalWidth === 0) {
      muatUlangStreamKamera();
    }
  }, 2000);
}

async function muatStatus() {
  try {
    const r = await fetch("/api/status");
    const d = await r.json();
    document.getElementById("status").textContent = d.teks;
    document.getElementById("mode").textContent = d.mode;
    document.getElementById("nama-wajah").textContent = d.nama || "-";
    document.getElementById("arduino").textContent =
      d.arduino ? "tersambung" : "simulasi";
    const jml = d.jumlah_foto || 30;
    document.getElementById("progres").textContent =
      `${d.daftar_hitung || 0}/${jml} foto`;

    const sesiTeks = d.waktu_mulai_sesi || "-";
    document.getElementById("jam-sesi").textContent = sesiTeks;
    document.getElementById("jam-sesi-detail").textContent = sesiTeks;

    const badge = document.getElementById("badge");
    badge.textContent = d.badge_label || "MENUNGGU";
    badge.className = `badge badge-${d.badge_tipe || "menunggu"}`;

    if (d.latih_pesan) {
      document.getElementById("pesan").textContent = d.latih_pesan;
    }
    if (d.aksi_pesan) {
      document.getElementById("balasan-aksi").textContent = d.aksi_pesan;
    }
  } catch (e) {}
}

function escapeHtml(teks) {
  return String(teks ?? "").replace(/[&<>"']/g, function(c) {
    return {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;"
    }[c];
  });
}

async function muatLog() {
  try {
    const r = await fetch("/api/log");
    const d = await r.json();
    const tbody = document.getElementById("log");
    if (!Array.isArray(d) || d.length === 0) {
      tbody.innerHTML = '<tr><td colspan="3" class="log-kosong">Belum ada catatan kehadiran.</td></tr>';
      return;
    }
    tbody.innerHTML = d.map(
      x => `<tr><td class="sel-nama" title="${escapeHtml(x.nama)}">${escapeHtml(x.nama)}</td><td class="sel-waktu">${escapeHtml(x.waktu)}</td><td class="sel-status">${escapeHtml(x.status)}</td></tr>`
    ).join("");
  } catch (e) {}
}

async function daftar() {
  const nama = document.getElementById("nama").value.trim();
  if (!nama) { alert("Isi nama dulu."); return; }
  const r = await fetch("/api/daftar", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({nama})
  });
  const d = await r.json();
  document.getElementById("pesan").textContent = d.pesan;
}

async function latih() {
  const r = await fetch("/api/latih", {method: "POST"});
  const d = await r.json();
  document.getElementById("pesan").textContent = d.pesan;
}

async function buka() {
  const r = await fetch("/api/buka", {method: "POST"});
  const d = await r.json();
  document.getElementById("balasan-aksi").textContent = d.pesan;
}

async function resetSesi() {
  const waktuBaru = new Date().toISOString().replace("T", " ").slice(0, 19);
  const r = await fetch("/api/reset_sesi", {method: "POST"});
  if (r.ok) {
    const d = await r.json();
    const mulai = d.waktu_mulai_sesi || waktuBaru;
    document.getElementById("jam-sesi").textContent = mulai;
    document.getElementById("jam-sesi-detail").textContent = mulai;
    document.getElementById("balasan-aksi").textContent =
      d.pesan || ("Sesi direset. Mulai sesi: " + mulai);
  } else {
    const statusFallbackMsg = "Sesi direset secara lokal. Mulai sesi: " + waktuBaru;
    document.getElementById("jam-sesi").textContent = waktuBaru;
    document.getElementById("jam-sesi-detail").textContent = waktuBaru;
    document.getElementById("balasan-aksi").textContent = statusFallbackMsg;
  }
}

async function hapusLogKehadiran() {
  if (!confirm("Hapus semua catatan kehadiran dari database? Data yang dihapus tidak bisa dikembalikan.")) {
    return;
  }
  const r = await fetch("/api/hapus_log", {method: "POST"});
  if (r.ok) {
    const d = await r.json();
    document.getElementById("pesan-log").textContent =
      d.pesan || "Semua log kehadiran berhasil dihapus.";
    await muatLog();
  } else {
    document.getElementById("pesan-log").textContent =
      "Gagal menghapus log kehadiran.";
  }
}

muatSetinganKameraAwal();
pasangPemulihanStreamKamera();
setInterval(muatStatus, 1000);
setInterval(muatLog, 2000);
muatStatus();
muatLog();
</script>
</body>
</html>
"""


@app.route("/")
def beranda():
    return render_template_string(HALAMAN)


@app.route("/video_feed")
def video_feed():
    def hasilkan():
        while True:
            with status.kunci:
                jpg = status.frame_jpg
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            time.sleep(0.05)

    return Response(
        hasilkan(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/status")
def api_status():
    with status.kunci:
        return jsonify({
            "teks": status.teks,
            "badge_tipe": status.badge_tipe,
            "badge_label": status.badge_label,
            "nama": status.nama,
            "mode": status.mode,
            "daftar_nama": status.daftar_nama,
            "daftar_hitung": status.daftar_hitung,
            "jumlah_foto": JUMLAH_FOTO,
            "latih_pesan": status.latih_pesan,
            "aksi_pesan": status.aksi_pesan,
            "arduino": status.arduino,
            "waktu_mulai_sesi": status.waktu_mulai_sesi,
        })


@app.route("/api/log")
def api_log():
    koneksi = sqlite3.connect(BERKAS_DB)
    koneksi.row_factory = sqlite3.Row
    baris = koneksi.execute(
        "SELECT nama, waktu, status FROM absensi ORDER BY id DESC LIMIT 20"
    ).fetchall()
    koneksi.close()
    return jsonify([dict(b) for b in baris])


@app.route("/api/daftar", methods=["POST"])
def api_daftar():
    nama = request.json.get("nama", "").strip()
    if not nama:
        return jsonify({"pesan": "Nama kosong."}), 400
    with status.kunci:
        status.mode = "daftar"
        status.daftar_nama = nama
        status.daftar_hitung = 0
        status.latih_pesan = ""
    return jsonify({"pesan": f"Merekam {nama} (0/{JUMLAH_FOTO} foto)..."})


@app.route("/api/latih", methods=["POST"])
def api_latih():
    def kerja():
        pesan = latih_model_sface()
        with status.kunci:
            status.latih_pesan = pesan

    threading.Thread(target=kerja, daemon=True).start()
    return jsonify({"pesan": "Melatih model SFace..."})


@app.route("/api/buka", methods=["POST"])
def api_buka():
    pesan = kirim_perintah_buka()
    with status.kunci:
        status.aksi_pesan = pesan
    return jsonify({"pesan": pesan})


@app.route("/api/reset_sesi", methods=["POST"])
def api_reset_sesi():
    waktu_baru = reset_sesi_internal()
    pesan = f"Sesi direset. Mulai sesi: {waktu_baru}"
    with status.kunci:
        status.aksi_pesan = pesan
    return jsonify({"pesan": pesan, "waktu_mulai_sesi": waktu_baru})


@app.route("/api/hapus_log", methods=["POST"])
@app.route("/api/reset_log", methods=["POST"])
def api_hapus_log():
    hapus_semua_log()
    with status.kunci:
        status.tercatat_sesi = set()
        status.terakhir_absen.clear()
    pesan = "Semua log kehadiran berhasil dihapus dari database."
    return jsonify({"pesan": pesan, "terhapus": True})


@app.route("/api/setingan_kamera", methods=["GET"])
def api_get_setingan_kamera():
    with status.kunci:
        return jsonify({
            "indeks": status.indeks_kamera,
            "lebar": status.lebar_kamera,
            "tinggi": status.tinggi_kamera,
            "resolusi": f"{status.lebar_kamera}x{status.tinggi_kamera}",
            "kecerahan": status.kecerahan_kamera,
        })


@app.route("/api/setingan_kamera", methods=["POST"])
def api_post_setingan_kamera():
    data = request.get_json(silent=True) or {}
    try:
        resolusi = str(data.get("resolusi", ""))
        bagian = resolusi.lower().split("x")
        if len(bagian) != 2:
            raise ValueError("Format resolusi tidak valid.")
        lebar = int(bagian[0])
        tinggi = int(bagian[1])
        indeks = int(data.get("indeks", 0))
        kecerahan = int(data.get("kecerahan", 50))
        hasil = simpan_setingan_kamera_ke_berkas(
            indeks, lebar, tinggi, kecerahan
        )
    except (TypeError, ValueError) as e:
        return jsonify({"pesan": f"Setingan kamera tidak valid: {e}"}), 400

    with status.kunci:
        status.indeks_kamera = hasil["indeks"]
        status.lebar_kamera = hasil["lebar"]
        status.tinggi_kamera = hasil["tinggi"]
        status.kecerahan_kamera = hasil["kecerahan"]
        status.kamera_perlu_muat_ulang = True

    pesan = (
        f"Setingan tersimpan ke inti_visi.py (Kamera {hasil['indeks']}, "
        f"{hasil['resolusi']}, kecerahan {hasil['kecerahan']}) dan kamera dimuat ulang."
    )
    return jsonify({**hasil, "pesan": pesan})


if __name__ == "__main__":
    siapkan_database()
    threading.Thread(target=loop_visi, daemon=True).start()
    print("Buka http://localhost:5000 di browser.")
    app.run(host="127.0.0.1", port=5000, threaded=True)
