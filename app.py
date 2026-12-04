# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import os
import sqlite3
import threading
import time
import cv2
from flask import Flask, Response, jsonify, render_template, request

from inti_visi import (
    AMBANG_COSINE_SFACE,
    BAUD_SERIAL,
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
from penyimpanan import (
    PENGATURAN_DEFAULT,
    ambil_log_terbaru,
    ambil_nama_tercatat_sesi,
    ambil_penerima_telegram,
    ambil_semua_pengaturan,
    ambil_siswa_by_nama,
    bersihkan_nama_pengguna,
    catat_kehadiran_db,
    cek_jam_dalam_rentang,
    daftar_semua_siswa,
    daftarkan_atau_perbarui_siswa,
    hapus_penerima_telegram,
    hapus_semua_log_db,
    hitung_status_kehadiran,
    muat_env_lokal,
    ringkasan_harian,
    siapkan_database,
    simpan_penerima_telegram,
    simpan_pengaturan,
    sinkronkan_siswa_dari_dataset,
    validasi_hhmm,
)
from telegram_bot import telegram_layanan

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))


class StatusSistem:
    def __init__(self):
        self.kunci = threading.Lock()
        self.frame_jpg = None
        self.teks = "Menunggu wajah..."
        self.badge_tipe = "menunggu"  # menunggu | dikenali | terbuka | ditolak
        self.badge_label = "MENUNGGU"
        self.nama = "-"
        self.skor_kemiripan = 0.0
        self.kedipan = 0
        self.mode = "jalan"
        self.daftar_nama = ""
        self.daftar_hitung = 0
        self.latih_pesan = ""
        self.aksi_pesan = ""
        self.arduino = False
        self.pintu_terbuka_hingga = 0.0
        self.waktu_mulai_sesi = time.strftime("%Y-%m-%d %H:%M:%S")
        self.tercatat_sesi = set()
        self.terakhir_absen = {}
        self.antrean_acc = {}
        self.pelacak = PelacakLiveness()
        self.reset_pelacak_diminta = False
        self.teks_sukses_terakhir = ""
        self.tampil_info_hingga = 0.0
        self.info_tahan_teks = ""
        self.info_tahan_badge_tipe = "menunggu"
        self.info_tahan_badge_label = "MENUNGGU"
        self.info_tahan_nama = "-"
        self.pengaturan = dict(PENGATURAN_DEFAULT)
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


def inisialisasi_sistem():
    """Memuat .env, menyiapkan database SQLite, dan menyinkronkan status sesi aktif."""
    muat_env_lokal(os.path.join(BASE_DIR, ".env"))
    siapkan_database()
    cfg = ambil_semua_pengaturan()
    sesi_id = cfg.get("sesi_aktif_id", "")
    tercatat = (
        ambil_nama_tercatat_sesi(sesi_id)
        if cfg.get("status_presensi") == "aktif" and sesi_id
        else set()
    )
    with status.kunci:
        status.pengaturan = cfg
        if cfg.get("status_presensi") == "aktif" and cfg.get("waktu_mulai_presensi"):
            status.waktu_mulai_sesi = cfg["waktu_mulai_presensi"]
        status.tercatat_sesi = tercatat


def _tahan_info_sementara(
    badge_tipe, badge_label, teks, nama="-", durasi=2.0, sekarang=None
):
    if sekarang is None:
        sekarang = time.time()
    with status.kunci:
        status.info_tahan_badge_tipe = badge_tipe
        status.info_tahan_badge_label = badge_label
        status.info_tahan_teks = teks
        status.info_tahan_nama = nama
        status.tampil_info_hingga = sekarang + durasi


def reset_sesi_internal():
    waktu_baru = time.strftime("%Y-%m-%d %H:%M:%S")
    sesi_baru = time.strftime("%Y%m%d-%H%M%S")
    with status.kunci:
        st_pres = status.pengaturan.get("status_presensi", "belum_mulai")
        status.waktu_mulai_sesi = waktu_baru
        status.tercatat_sesi = set()
        status.terakhir_absen.clear()
        status.antrean_acc.clear()
        status.tampil_info_hingga = 0.0
        status.teks_sukses_terakhir = ""
        status.pelacak.reset(hapus_sukses=True)
        status.reset_pelacak_diminta = True

    if st_pres == "aktif":
        cfg_baru = simpan_pengaturan(
            {"sesi_aktif_id": sesi_baru, "waktu_mulai_presensi": waktu_baru}
        )
        with status.kunci:
            status.pengaturan = cfg_baru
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
    with status.kunci:
        status.pintu_terbuka_hingga = time.time() + 5.0
    with arduino_bersama["kunci"]:
        hubungan = arduino_bersama["hubungan"]
        if hubungan is None:
            return "SIMULASI: palang dibuka 5 detik (Arduino belum tersambung)."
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


def proses_verifikasi_lolos(nama, skor_kemiripan, frame_jpg_bersih=None, sekarang=None):
    """
    Menjalankan aturan palang gerbang kelas 4 kasus setelah wajah & kedip lolos:
    1. Tepat waktu -> buka palang + catat HADIR + notif Telegram.
    2. Sudah tercatat di sesi ini (izin toilet) -> buka palang tanpa catat ulang.
    3. Terlambat (belum tercatat & lewat batas) -> tahan palang + masuk antrean ACC.
    4. Mode Terkunci / Manual / Di luar jam / Presensi belum mulai/ditutup -> tahan palang.
    """
    if sekarang is None:
        sekarang = time.time()

    with status.kunci:
        cfg = dict(status.pengaturan)
        sudah_hadir_sesi = nama in status.tercatat_sesi

    mode_kontrol = cfg.get("mode_kontrol", "otomatis")

    if mode_kontrol == "terkunci":
        teks = "Mode Terkunci: palang tidak dapat dibuka."
        _tahan_info_sementara("ditolak", "TERKUNCI", teks, nama, 2.0, sekarang)
        status.pelacak.reset()
        return False, "ditolak", "TERKUNCI", teks

    if cfg.get("jam_aktif_aktif"):
        jam_kini = time.strftime("%H:%M", time.localtime(sekarang))
        if not cek_jam_dalam_rentang(
            jam_kini,
            cfg.get("jam_aktif_mulai", "06:00"),
            cfg.get("jam_aktif_selesai", "18:00"),
        ):
            teks = "Di luar jam aktif pintu. Palang tetap tertutup."
            _tahan_info_sementara("ditolak", "DI LUAR JAM", teks, nama, 2.0, sekarang)
            status.pelacak.reset()
            return False, "ditolak", "DI LUAR JAM", teks

    if mode_kontrol == "manual":
        teks = f"{nama} lolos verifikasi. Mode Manual: buka palang lewat tombol web."
        _tahan_info_sementara("dikenali", "MODE MANUAL", teks, nama, 2.0, sekarang)
        status.pelacak.reset()
        return False, "dikenali", "MODE MANUAL", teks

    st_pres = cfg.get("status_presensi", "belum_mulai")

    if st_pres == "belum_mulai":
        teks = f"{nama} dikenali (cos {skor_kemiripan:.2f}). Klik Mulai Presensi dulu."
        _tahan_info_sementara("menunggu", "BELUM MULAI", teks, nama, 2.0, sekarang)
        status.pelacak.reset()
        return False, "menunggu", "BELUM MULAI", teks

    if sudah_hadir_sesi:
        kirim_perintah_buka()
        teks = f"{nama} sudah presensi — palang terbuka (izin keluar/masuk)."
        with status.kunci:
            status.teks_sukses_terakhir = teks
        status.pelacak.tandai_sukses(nama, sekarang)
        return True, "terbuka", "TERBUKA", teks

    if st_pres == "ditutup":
        teks = "Presensi sudah ditutup. Palang tidak terbuka otomatis."
        _tahan_info_sementara("ditolak", "PRESENSI DITUTUP", teks, nama, 2.0, sekarang)
        status.pelacak.reset()
        return False, "ditolak", "PRESENSI DITUTUP", teks

    status_hadir = hitung_status_kehadiran(cfg, sekarang)

    if status_hadir == "HADIR":
        kirim_perintah_buka()
        hasil = catat_kehadiran_db(
            nama, "HADIR", skor_kemiripan, cfg.get("sesi_aktif_id", "")
        )
        with status.kunci:
            status.tercatat_sesi.add(nama)
            status.terakhir_absen[nama] = sekarang
            status.antrean_acc.pop(nama, None)
            teks = f"{nama} HADIR (cos {skor_kemiripan:.2f}). Palang terbuka."
            status.teks_sukses_terakhir = teks
        telegram_layanan.kirim_notifikasi_akses_async(
            nama,
            hasil["id_siswa"],
            hasil["waktu"],
            "HADIR",
            skor_kemiripan,
            frame_jpg_bersih,
        )
        status.pelacak.tandai_sukses(nama, sekarang)
        return True, "terbuka", "TERBUKA", teks

    siswa = ambil_siswa_by_nama(nama)
    id_siswa = siswa["id_siswa"] if siswa else ""
    waktu_minta = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(sekarang))
    with status.kunci:
        entri_lama = status.antrean_acc.get(nama)
        sudah_notif = bool(entri_lama and entri_lama.get("sudah_notif"))
        status.antrean_acc[nama] = {
            "nama": nama,
            "id_siswa": id_siswa,
            "skor": float(skor_kemiripan),
            "waktu_minta": waktu_minta,
            "frame_jpg": frame_jpg_bersih,
            "sudah_notif": True,
        }
    if not sudah_notif:
        telegram_layanan.kirim_notifikasi_terlambat_async(
            nama, id_siswa, waktu_minta, skor_kemiripan, frame_jpg_bersih
        )
    teks = f"{nama} TERLAMBAT — Palang ditahan, menunggu ACC guru/dosen!"
    _tahan_info_sementara("dikenali", "MENUNGGU ACC", teks, nama, 2.5, sekarang)
    status.pelacak.reset()
    return False, "dikenali", "MENUNGGU ACC", teks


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


def _gambar_hud_bar(frame, teks):
    lebar = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (lebar, 38), (17, 17, 17), -1)
    cv2.putText(
        frame,
        teks,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def loop_visi():
    pengklasifikasi_mata = ambil_pengklasifikasi_mata()
    clahe = buat_clahe()
    inisialisasi_sistem()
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
                status.skor_kemiripan = 0.0
                status.kedipan = 0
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
            teks_sukses_tahan = status.teks_sukses_terakhir
            tampil_info_hingga = status.tampil_info_hingga
            info_tahan_teks = status.info_tahan_teks
            info_tahan_tipe = status.info_tahan_badge_tipe
            info_tahan_label = status.info_tahan_badge_label
            info_tahan_nama = status.info_tahan_nama

        teks = "Menunggu wajah..."
        badge_tipe = "menunggu"
        badge_label = "MENUNGGU"
        nama_saat_ini = "-"
        skor_saat_ini = 0.0
        kedipan_saat_ini = pelacak.kedipan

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
            teks = teks_sukses_tahan or f"{pelacak.nama_sukses} dikenali, kedip OK. Palang terbuka."
            badge_tipe = "terbuka"
            badge_label = "TERBUKA"
            kedipan_saat_ini = 1
        elif sekarang < tampil_info_hingga:
            nama_saat_ini = info_tahan_nama
            teks = info_tahan_teks
            badge_tipe = info_tahan_tipe
            badge_label = info_tahan_label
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
                    skor_saat_ini = float(skor_kemiripan)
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
                            kedipan_saat_ini = pelacak.kedipan
                            cv2.putText(
                                frame,
                                f"{nama} | cos:{skor_saat_ini:.2f} | kedip:{kedipan_saat_ini}",
                                (x, max(58, y - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.58,
                                (0, 255, 0),
                                2,
                            )
                            if lolos:
                                ok_jpg, buf_jpg = cv2.imencode(".jpg", frame)
                                frame_jpg_bersih = buf_jpg.tobytes() if ok_jpg else None
                                _, badge_tipe, badge_label, teks = proses_verifikasi_lolos(
                                    nama, skor_saat_ini, frame_jpg_bersih, sekarang
                                )
                                kandidat_nama = None
                                hitung_konfirmasi = 0
                            elif gagal_waktu:
                                teks = "Liveness gagal. Foto atau wajah diam ditolak."
                                badge_tipe = "ditolak"
                                badge_label = "DITOLAK"
                                pelacak.reset()
                                kandidat_nama = None
                                hitung_konfirmasi = 0
                            else:
                                teks = (
                                    f"{nama} (cos {skor_saat_ini:.2f}) — silakan berkedip "
                                    f"({sisa:.1f} detik)."
                                )
                                badge_tipe = "dikenali"
                                badge_label = f"MENUNGGU KEDIP ({sisa:.1f}s)"
                        else:
                            cv2.rectangle(
                                frame, (x, y), (x + w, y + h), (0, 200, 255), 2
                            )
                            cv2.putText(
                                frame,
                                f"Verifikasi... cos:{skor_saat_ini:.2f}",
                                (x, max(58, y - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.58,
                                (0, 200, 255),
                                2,
                            )
                            teks = f"Memverifikasi wajah... (cos {skor_saat_ini:.2f})"
                            badge_tipe = "menunggu"
                            badge_label = "MEMVERIFIKASI"
                    else:
                        kandidat_nama = None
                        hitung_konfirmasi = 0
                        pelacak.reset()
                        cv2.rectangle(
                            frame, (x, y), (x + w, y + h), (0, 0, 255), 2
                        )
                        cv2.putText(
                            frame,
                            f"Tidak dikenal | cos:{skor_saat_ini:.2f}",
                            (x, max(58, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (0, 0, 255),
                            2,
                        )
                        teks = f"Wajah tidak dikenal (cos {skor_saat_ini:.2f})."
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

        _gambar_hud_bar(frame, teks)
        sukses, jpg = cv2.imencode(".jpg", frame)
        if sukses:
            with status.kunci:
                status.frame_jpg = jpg.tobytes()
                status.teks = teks
                status.badge_tipe = badge_tipe
                status.badge_label = badge_label
                status.nama = nama_saat_ini
                status.skor_kemiripan = skor_saat_ini
                status.kedipan = kedipan_saat_ini
        time.sleep(0.03)


@app.route("/")
def beranda():
    return render_template("dashboard.html")


@app.route("/kontrol")
def halaman_kontrol():
    return render_template("kontrol.html")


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
    sekarang = time.time()
    with status.kunci:
        antrean_list = [
            {
                "nama": v["nama"],
                "id_siswa": v["id_siswa"],
                "skor": round(v["skor"], 3),
                "waktu_minta": v["waktu_minta"],
            }
            for v in status.antrean_acc.values()
        ]
        pintu_terbuka = sekarang < status.pintu_terbuka_hingga
        return jsonify({
            "teks": status.teks,
            "badge_tipe": status.badge_tipe,
            "badge_label": status.badge_label,
            "nama": status.nama,
            "skor_kemiripan": round(status.skor_kemiripan, 3),
            "ambang_sface": AMBANG_COSINE_SFACE,
            "kedipan": status.kedipan,
            "mode": status.mode,
            "daftar_nama": status.daftar_nama,
            "daftar_hitung": status.daftar_hitung,
            "jumlah_foto": JUMLAH_FOTO,
            "latih_pesan": status.latih_pesan,
            "aksi_pesan": status.aksi_pesan,
            "arduino": status.arduino,
            "pintu_terbuka": pintu_terbuka,
            "waktu_mulai_sesi": status.waktu_mulai_sesi,
            "pengaturan": dict(status.pengaturan),
            "antrean_acc": antrean_list,
            "telegram": telegram_layanan.info_status(),
        })


@app.route("/api/log")
def api_log():
    return jsonify(ambil_log_terbaru(limit=50))


@app.route("/api/ringkasan")
def api_ringkasan():
    return jsonify(ringkasan_harian())


@app.route("/api/daftar", methods=["POST"])
def api_daftar():
    data = request.get_json(silent=True) or {}
    nama = bersihkan_nama_pengguna(data.get("nama", ""))
    id_siswa = str(data.get("id_siswa", "")).strip()
    if not nama:
        return jsonify({"pesan": "Nama kosong atau tidak valid."}), 400
    try:
        siswa = daftarkan_atau_perbarui_siswa(nama, id_siswa=id_siswa)
    except ValueError as e:
        return jsonify({"pesan": str(e)}), 400

    with status.kunci:
        status.mode = "daftar"
        status.daftar_nama = siswa["nama"]
        status.daftar_hitung = 0
        status.latih_pesan = ""
    return jsonify({
        "pesan": f"Merekam {siswa['nama']} ({siswa['id_siswa']}) — 0/{JUMLAH_FOTO} foto...",
        "siswa": siswa,
    })


@app.route("/api/daftar/batal", methods=["POST"])
def api_daftar_batal():
    with status.kunci:
        nama_batal = status.daftar_nama
        status.mode = "jalan"
        status.daftar_hitung = 0
        pesan = (
            f"Perekaman {nama_batal} dibatalkan." if nama_batal else "Perekaman dibatalkan."
        )
        status.latih_pesan = pesan
    return jsonify({"pesan": pesan})


@app.route("/api/latih", methods=["POST"])
def api_latih():
    def kerja():
        pesan = latih_model_sface()
        sinkronkan_siswa_dari_dataset()
        with status.kunci:
            status.latih_pesan = pesan

    threading.Thread(target=kerja, daemon=True).start()
    return jsonify({"pesan": "Melatih model SFace..."})


@app.route("/api/buka", methods=["POST"])
def api_buka():
    with status.kunci:
        mode_kontrol = status.pengaturan.get("mode_kontrol", "otomatis")
    if mode_kontrol == "terkunci":
        pesan = "Mode Terkunci aktif. Ubah mode ke Otomatis atau Manual dulu untuk membuka palang."
        with status.kunci:
            status.aksi_pesan = pesan
        return jsonify({"pesan": pesan, "ok": False}), 403

    pesan = kirim_perintah_buka()
    with status.kunci:
        status.aksi_pesan = pesan
    return jsonify({"pesan": pesan, "ok": True})


@app.route("/api/presensi/mulai", methods=["POST"])
def api_presensi_mulai():
    data = request.get_json(silent=True) or {}
    pembaruan = {}
    if "mode_terlambat" in data:
        m = str(data.get("mode_terlambat", "")).strip().lower()
        if m in ("menit", "jam"):
            pembaruan["mode_terlambat"] = m
    if "toleransi_terlambat_menit" in data:
        try:
            tol = max(0, min(1440, int(data.get("toleransi_terlambat_menit", 15))))
            pembaruan["toleransi_terlambat_menit"] = tol
        except (TypeError, ValueError):
            return jsonify({"pesan": "Toleransi menit harus berupa angka."}), 400
    if "jam_batas_terlambat" in data:
        pembaruan["jam_batas_terlambat"] = validasi_hhmm(
            data.get("jam_batas_terlambat"), "08:00"
        )

    waktu_baru = time.strftime("%Y-%m-%d %H:%M:%S")
    sesi_baru = time.strftime("%Y%m%d-%H%M%S")
    pembaruan.update({
        "status_presensi": "aktif",
        "sesi_aktif_id": sesi_baru,
        "waktu_mulai_presensi": waktu_baru,
    })
    cfg_baru = simpan_pengaturan(pembaruan)

    with status.kunci:
        status.pengaturan = cfg_baru
        status.waktu_mulai_sesi = waktu_baru
        status.tercatat_sesi = set()
        status.terakhir_absen.clear()
        status.antrean_acc.clear()
        status.tampil_info_hingga = 0.0
        status.teks_sukses_terakhir = ""
        status.pelacak.reset(hapus_sukses=True)
        status.reset_pelacak_diminta = True
        pesan = f"Presensi dimulai pada {waktu_baru}."
        status.aksi_pesan = pesan

    return jsonify({"ok": True, "pesan": pesan, "pengaturan": cfg_baru})


@app.route("/api/presensi/tutup", methods=["POST"])
def api_presensi_tutup():
    data = request.get_json(silent=True) or {}
    kirim_rekap = bool(data.get("kirim_rekap", False))
    cfg_baru = simpan_pengaturan({"status_presensi": "ditutup"})
    with status.kunci:
        status.pengaturan = cfg_baru
        status.antrean_acc.clear()
        status.tampil_info_hingga = 0.0
    pesan = "Presensi ditutup."
    if kirim_rekap:
        hasil_rekap = telegram_layanan.kirim_rekap_harian()
        pesan += f" {hasil_rekap['pesan']}"
    with status.kunci:
        status.aksi_pesan = pesan
    return jsonify({"ok": True, "pesan": pesan, "pengaturan": cfg_baru})


@app.route("/api/acc_terlambat", methods=["POST"])
def api_acc_terlambat():
    data = request.get_json(silent=True) or {}
    nama = str(data.get("nama", "")).strip()
    aksi = str(data.get("aksi", "")).strip().lower()
    if not nama or aksi not in ("acc", "tolak"):
        return jsonify({"pesan": "Parameter nama dan aksi ('acc'/'tolak') wajib diisi."}), 400

    with status.kunci:
        entri = status.antrean_acc.pop(nama, None)
        cfg = dict(status.pengaturan)

    if entri is None:
        return jsonify({"pesan": f"Tidak ada antrean ACC untuk {nama}."}), 404

    if aksi == "tolak":
        pesan = f"Izin masuk terlambat untuk {nama} ditolak."
        with status.kunci:
            status.aksi_pesan = pesan
        _tahan_info_sementara("ditolak", "DITOLAK", pesan, nama, 2.0)
        return jsonify({"ok": True, "pesan": pesan})

    pesan_servo = kirim_perintah_buka()
    hasil = catat_kehadiran_db(
        nama, "TERLAMBAT", entri.get("skor", 0.0), cfg.get("sesi_aktif_id", "")
    )
    sekarang = time.time()
    teks_sukses = f"{nama} di-ACC masuk (TERLAMBAT). Palang terbuka."
    with status.kunci:
        status.tercatat_sesi.add(nama)
        status.terakhir_absen[nama] = sekarang
        status.teks_sukses_terakhir = teks_sukses
        status.aksi_pesan = f"{teks_sukses} ({pesan_servo})"

    telegram_layanan.kirim_notifikasi_akses_async(
        nama,
        hasil["id_siswa"],
        hasil["waktu"],
        "TERLAMBAT",
        entri.get("skor", 0.0),
        entri.get("frame_jpg"),
    )
    status.pelacak.tandai_sukses(nama, sekarang)
    return jsonify({"ok": True, "pesan": teks_sukses, "catatan": hasil})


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
    hapus_semua_log_db()
    with status.kunci:
        status.tercatat_sesi = set()
        status.terakhir_absen.clear()
        status.antrean_acc.clear()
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


@app.route("/api/pengaturan", methods=["GET"])
def api_get_pengaturan():
    with status.kunci:
        return jsonify(dict(status.pengaturan))


@app.route("/api/pengaturan", methods=["POST"])
def api_post_pengaturan():
    data = request.get_json(silent=True) or {}
    pembaruan = {}

    if "mode_kontrol" in data:
        mk = str(data.get("mode_kontrol", "")).strip().lower()
        if mk not in ("otomatis", "manual", "terkunci"):
            return jsonify({"pesan": "Mode kontrol tidak valid."}), 400
        pembaruan["mode_kontrol"] = mk

    if "mode_terlambat" in data:
        mt = str(data.get("mode_terlambat", "")).strip().lower()
        if mt not in ("menit", "jam"):
            return jsonify({"pesan": "Mode terlambat tidak valid."}), 400
        pembaruan["mode_terlambat"] = mt

    if "toleransi_terlambat_menit" in data:
        try:
            tol = max(0, min(1440, int(data.get("toleransi_terlambat_menit", 15))))
            pembaruan["toleransi_terlambat_menit"] = tol
        except (TypeError, ValueError):
            return jsonify({"pesan": "Toleransi menit harus angka."}), 400

    for kunci_jam, default_jam in (
        ("jam_batas_terlambat", "08:00"),
        ("jam_aktif_mulai", "06:00"),
        ("jam_aktif_selesai", "18:00"),
        ("jam_notif_mulai", "06:00"),
        ("jam_notif_selesai", "21:00"),
    ):
        if kunci_jam in data:
            pembaruan[kunci_jam] = validasi_hhmm(data.get(kunci_jam), default_jam)

    for kunci_bool in (
        "jam_aktif_aktif",
        "jam_notif_aktif",
        "telegram_kirim_foto_admin",
        "telegram_kirim_foto_wali",
    ):
        if kunci_bool in data:
            pembaruan[kunci_bool] = bool(data.get(kunci_bool))

    cfg_baru = simpan_pengaturan(pembaruan)
    with status.kunci:
        status.pengaturan = cfg_baru
        pesan = f"Pengaturan tersimpan (Mode: {cfg_baru['mode_kontrol'].upper()})."
        status.aksi_pesan = pesan

    return jsonify({"ok": True, "pesan": pesan, "pengaturan": cfg_baru})


@app.route("/api/siswa", methods=["GET"])
def api_get_siswa():
    return jsonify(daftar_semua_siswa(hanya_aktif=False))


@app.route("/api/siswa", methods=["POST"])
def api_post_siswa():
    data = request.get_json(silent=True) or {}
    nama = str(data.get("nama", "")).strip()
    if not nama:
        return jsonify({"pesan": "Nama siswa wajib diisi."}), 400
    try:
        siswa = daftarkan_atau_perbarui_siswa(
            nama=nama,
            id_siswa=str(data.get("id_siswa", "")).strip(),
            aktif=1 if data.get("aktif", True) else 0,
        )
    except ValueError as e:
        return jsonify({"pesan": str(e)}), 400
    return jsonify({"ok": True, "pesan": f"Data {siswa['nama']} tersimpan.", "siswa": siswa})


@app.route("/api/telegram/penerima", methods=["GET"])
def api_get_penerima_telegram():
    return jsonify(ambil_penerima_telegram())


@app.route("/api/telegram/penerima", methods=["POST"])
def api_post_penerima_telegram():
    data = request.get_json(silent=True) or {}
    try:
        hasil = simpan_penerima_telegram(
            chat_id=data.get("chat_id", ""),
            peran=data.get("peran", ""),
            id_siswa=data.get("id_siswa", ""),
            nama_tampil=data.get("nama_tampil", ""),
            kirim_foto=1 if data.get("kirim_foto", True) else 0,
            aktif=1 if data.get("aktif", True) else 0,
        )
    except ValueError as e:
        return jsonify({"pesan": str(e)}), 400
    return jsonify({"ok": True, "pesan": "Penerima Telegram tersimpan.", "penerima": hasil})


@app.route("/api/telegram/penerima/<chat_id>", methods=["DELETE"])
def api_delete_penerima_telegram(chat_id):
    hapus_penerima_telegram(chat_id)
    return jsonify({"ok": True, "pesan": f"Chat ID {chat_id} dihapus."})


@app.route("/api/telegram/tes", methods=["POST"])
def api_telegram_tes():
    data = request.get_json(silent=True) or {}
    hasil = telegram_layanan.kirim_tes(chat_id=data.get("chat_id"))
    kode = 200 if hasil["ok"] else 400
    return jsonify(hasil), kode


@app.route("/api/telegram/rekap", methods=["POST"])
def api_telegram_rekap():
    hasil = telegram_layanan.kirim_rekap_harian()
    kode = 200 if hasil["ok"] else 400
    return jsonify(hasil), kode


inisialisasi_sistem()

if __name__ == "__main__":
    inisialisasi_sistem()
    threading.Thread(target=loop_visi, daemon=True).start()
    print("Buka http://localhost:5000 di browser.")
    app.run(host="127.0.0.1", port=5000, threaded=True)
