# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import hmac
import os
import threading
import time
from functools import wraps

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from inti_visi import (
    AMBANG_ANTISPOOF_DEFAULT,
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
    ambil_model_antispoof,
    ambil_pengenal_sface,
    ambil_pengklasifikasi_mata,
    buat_clahe,
    cek_keaslian_wajah_antispoof,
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
muat_env_lokal(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip() or os.urandom(24)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


def ambil_kredensial_admin():
    """Membaca kredensial Admin hanya dari environment/.env (tanpa hardcode di kode)."""
    user = os.environ.get("ADMIN_USER", "").strip()
    pw = os.environ.get("ADMIN_PASSWORD", "").strip()
    return user, pw, bool(user and pw)


def sudah_login_admin():
    return bool(session.get("admin_autentikasi"))


def _tujuan_redirect_aman(target):
    t = str(target or "").strip()
    if t.startswith("/") and not t.startswith("//"):
        return t
    return url_for("halaman_admin")


def wajib_admin_halaman(fn):
    @wraps(fn)
    def pembungkus(*args, **kwargs):
        if not sudah_login_admin():
            return redirect(url_for("halaman_login", next=request.path))
        return fn(*args, **kwargs)

    return pembungkus


def wajib_admin_api(fn):
    @wraps(fn)
    def pembungkus(*args, **kwargs):
        if not sudah_login_admin():
            return (
                jsonify(
                    {
                        "ok": False,
                        "pesan": "Akses ditolak. Silakan login sebagai Admin terlebih dahulu.",
                    }
                ),
                401,
            )
        return fn(*args, **kwargs)

    return pembungkus


class StatusSistem:
    def __init__(self):
        self.kunci = threading.Lock()
        self.frame_jpg = None
        self.frame_id = 0
        self.teks = "Menunggu wajah..."
        self.badge_tipe = "menunggu"  # menunggu | dikenali | terbuka | ditolak
        self.badge_label = "MENUNGGU"
        self.nama = "-"
        self.skor_kemiripan = 0.0
        self.skor_keaslian = 0.0
        self.antispoof_tersedia = False
        self.kedipan = 0
        self.mode = "jalan"
        self.daftar_nama = ""
        self.daftar_hitung = 0
        self.latih_pesan = ""
        self.aksi_pesan = ""
        self.arduino = False
        self.pintu_terbuka_hingga = 0.0
        self.led_state = "IDLE"  # IDLE | WAIT | LATE | OPEN | DENY | ALARM
        self.led_terakhir_dikirim = ""
        self.led_tahan_state = ""
        self.led_tahan_hingga = 0.0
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
        # Event suara untuk browser laptop (SFX + Narasi)
        self.suara_id = 0
        self.suara_tipe = ""
        self.suara_teks = ""
        self.suara_prioritas = "normal"
        self.suara_cooldown = {}
        self.suara_terakhir_waktu = 0.0
        self.suara_terakhir_prioritas = "rendah"


status = StatusSistem()
arduino_bersama = {
    "hubungan": None,
    "kunci": threading.Lock(),
    "percobaan_terakhir": 0.0,
}


_PRIORITAS_DEFAULT_TIPE = {
    "belum_terdaftar": "bahaya",
    "spoof": "bahaya",
    "terbuka": "tinggi",
    "izin_keluar": "tinggi",
    "terlambat": "tinggi",
    "liveness_gagal": "tinggi",
    "terkunci": "tinggi",
    "aksi_tolak": "tinggi",
    "aksi_sukses": "tinggi",
    "minta_kedip": "normal",
    "aksi_info": "normal",
    "tidak_ada_wajah": "rendah",
}


def picu_suara(
    tipe,
    teks,
    kunci=None,
    cooldown=0.0,
    jeda_global=3.0,
    prioritas=None,
    sekarang=None,
):
    """Mencatat event suara baru (SFX + narasi) dengan cooldown per-event & jeda global."""
    if not teks:
        return False
    if sekarang is None:
        sekarang = time.time()
    kunci_efektif = kunci or tipe
    prio = prioritas or _PRIORITAS_DEFAULT_TIPE.get(tipe, "normal")
    with status.kunci:
        if cooldown > 0:
            terakhir = status.suara_cooldown.get(kunci_efektif, 0.0)
            if sekarang - terakhir < cooldown:
                return False
        # Jeda global menahan event rendah/normal agar tidak beruntun tanpa napas;
        # event penting/bahaya tetap dikirim ke browser lalu antre rapi setelah kalimat aktif selesai.
        if prio in ("rendah", "normal") and jeda_global > 0:
            if sekarang - status.suara_terakhir_waktu < jeda_global:
                return False
        status.suara_id += 1
        status.suara_tipe = tipe
        status.suara_teks = teks
        status.suara_prioritas = prio
        status.suara_cooldown[kunci_efektif] = sekarang
        status.suara_terakhir_waktu = sekarang
        status.suara_terakhir_prioritas = prio
    return True


def _tahan_led_sementara(led_state, durasi=2.5, sekarang=None):
    """Menahan warna LED (ALARM/LATE/DENY) beberapa detik agar sinkron dengan suara peringatan."""
    if led_state not in ("IDLE", "WAIT", "LATE", "OPEN", "DENY", "ALARM"):
        return
    if sekarang is None:
        sekarang = time.time()
    with status.kunci:
        if sekarang < status.pintu_terbuka_hingga and led_state != "OPEN":
            return
        status.led_tahan_state = led_state
        status.led_tahan_hingga = max(status.led_tahan_hingga, sekarang + durasi)
    kirim_status_led(led_state)


def evaluasi_jadwal_presensi(sekarang=None):
    """Membuka dan menutup sesi presensi secara otomatis sesuai jadwal jam buka–tutup."""
    if sekarang is None:
        sekarang = time.time()
    with status.kunci:
        cfg = dict(status.pengaturan)

    if not cfg.get("jadwal_presensi_aktif"):
        return False

    jam_buka = validasi_hhmm(cfg.get("jam_buka_presensi"), "07:00")
    jam_tutup = validasi_hhmm(cfg.get("jam_tutup_presensi"), "08:30")
    if jam_buka == jam_tutup:
        return False

    lt = time.localtime(sekarang)
    jam_kini = time.strftime("%H:%M", lt)
    tanggal_kini = time.strftime("%Y-%m-%d", lt)

    if jam_buka < jam_tutup:
        dalam_jadwal = jam_buka <= jam_kini < jam_tutup
        sebelum_buka = jam_kini < jam_buka
        tanggal_slot = tanggal_kini
    else:
        # Jadwal lintas tengah malam (misal 22:00 - 02:00)
        dalam_jadwal = jam_kini >= jam_buka or jam_kini < jam_tutup
        sebelum_buka = False
        tanggal_slot = (
            tanggal_kini
            if jam_kini >= jam_buka
            else time.strftime("%Y-%m-%d", time.localtime(sekarang - 86400))
        )

    kunci_slot = f"{tanggal_slot}|{jam_buka}-{jam_tutup}"
    st_pres = cfg.get("status_presensi", "belum_mulai")
    slot_terakhir = str(cfg.get("jadwal_slot_terakhir", "") or "")

    if dalam_jadwal:
        if st_pres != "aktif" and slot_terakhir != kunci_slot:
            waktu_baru = time.strftime("%Y-%m-%d %H:%M:%S", lt)
            sesi_baru = time.strftime("%Y%m%d-%H%M%S", lt)
            cfg_baru = simpan_pengaturan(
                {
                    "status_presensi": "aktif",
                    "sesi_aktif_id": sesi_baru,
                    "waktu_mulai_presensi": waktu_baru,
                    "jadwal_slot_terakhir": kunci_slot,
                }
            )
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
                status.aksi_pesan = (
                    f"Presensi otomatis dibuka sesuai jadwal ({jam_buka}–{jam_tutup})."
                )
            picu_suara(
                "aksi_sukses",
                "Presensi otomatis dibuka sesuai jadwal. Silakan arahkan wajah ke kamera.",
                kunci=f"jadwal_buka:{kunci_slot}",
                cooldown=30.0,
                sekarang=sekarang,
            )
            return True
        return False

    if st_pres == "aktif":
        cfg_baru = simpan_pengaturan({"status_presensi": "ditutup"})
        pesan = f"Presensi otomatis ditutup sesuai jadwal ({jam_tutup})."
        with status.kunci:
            status.pengaturan = cfg_baru
            status.antrean_acc.clear()
            status.tampil_info_hingga = 0.0
            status.aksi_pesan = pesan
        if cfg.get("jadwal_tutup_kirim_rekap"):
            threading.Thread(
                target=telegram_layanan.kirim_rekap_harian, daemon=True
            ).start()
        picu_suara(
            "aksi_info",
            "Waktu presensi selesai, presensi otomatis ditutup.",
            kunci=f"jadwal_tutup:{kunci_slot}",
            cooldown=30.0,
            prioritas="tinggi",
            sekarang=sekarang,
        )
        return True

    if sebelum_buka and st_pres == "ditutup" and slot_terakhir != kunci_slot:
        cfg_baru = simpan_pengaturan({"status_presensi": "belum_mulai"})
        with status.kunci:
            status.pengaturan = cfg_baru
        return True

    return False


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
    evaluasi_jadwal_presensi()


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

        hubungan = serial.Serial(PORT_SERIAL, BAUD_SERIAL, timeout=0.5)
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
            if hubungan is not None:
                with status.kunci:
                    status.led_terakhir_dikirim = ""

        tersambung = hubungan is not None

    with status.kunci:
        status.arduino = tersambung
    return tersambung


def kirim_status_led(state_baru):
    """Mengirim perintah status LED (IDLE/WAIT/LATE/DENY/ALARM) ke Arduino saat status berubah."""
    state_valid = (
        state_baru
        if state_baru in ("IDLE", "WAIT", "LATE", "OPEN", "DENY", "ALARM")
        else "IDLE"
    )
    with status.kunci:
        status.led_state = state_valid
        if state_valid == "OPEN":
            # Perintah OPEN dikirim lewat kirim_perintah_buka() agar servo tidak terpicu ganda
            return
        if status.led_terakhir_dikirim == state_valid:
            return
        status.led_terakhir_dikirim = state_valid

    with arduino_bersama["kunci"]:
        hubungan = arduino_bersama["hubungan"]
        if hubungan is None:
            return
        try:
            hubungan.write(f"{state_valid}\n".encode("ascii"))
        except Exception:
            try:
                hubungan.close()
            except Exception:
                pass
            arduino_bersama["hubungan"] = None
            with status.kunci:
                status.arduino = False
                status.led_terakhir_dikirim = ""


def kirim_perintah_buka():
    sinkronkan_arduino(paksa=False)
    with status.kunci:
        status.pintu_terbuka_hingga = time.time() + 5.0
        status.led_tahan_hingga = 0.0
        status.led_tahan_state = ""
        status.led_state = "OPEN"
        status.led_terakhir_dikirim = "OPEN"
    with arduino_bersama["kunci"]:
        hubungan = arduino_bersama["hubungan"]
        if hubungan is None:
            return "SIMULASI: palang dibuka 5 detik + LED Hijau (Arduino belum tersambung)."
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
                status.led_terakhir_dikirim = ""
            return f"Koneksi serial terputus ({e}). Kembali ke mode simulasi."


def proses_verifikasi_lolos(nama, skor_kemiripan, frame_jpg_bersih=None, sekarang=None):
    """
    Menjalankan aturan palang gerbang kelas 4 kasus setelah wajah & kedip lolos:
    1. Tepat waktu -> buka palang + catat HADIR + notif Telegram + voice sukses.
    2. Sudah tercatat di sesi ini (izin toilet) -> buka palang tanpa catat ulang.
    3. Terlambat (belum tercatat & lewat batas) -> tahan palang + masuk antrean ACC + voice terlambat.
    4. Mode Terkunci / Manual / Di luar jam / Presensi belum mulai/ditutup -> tahan palang + voice info.
    """
    if sekarang is None:
        sekarang = time.time()

    with status.kunci:
        cfg = dict(status.pengaturan)
        sudah_hadir_sesi = nama in status.tercatat_sesi

    mode_kontrol = cfg.get("mode_kontrol", "otomatis")

    if mode_kontrol == "terkunci":
        teks = "Mode Terkunci: palang tidak dapat dibuka."
        _tahan_info_sementara("ditolak", "TERKUNCI", teks, nama, 2.5, sekarang)
        _tahan_led_sementara("DENY", 2.5, sekarang)
        picu_suara("terkunci", "Palang sedang terkunci.", cooldown=8.0, sekarang=sekarang)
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
            _tahan_info_sementara("ditolak", "DI LUAR JAM", teks, nama, 2.5, sekarang)
            _tahan_led_sementara("DENY", 2.5, sekarang)
            picu_suara(
                "terkunci",
                "Di luar jam aktif pintu, palang tetap tertutup.",
                kunci="di_luar_jam",
                cooldown=8.0,
                sekarang=sekarang,
            )
            status.pelacak.reset()
            return False, "ditolak", "DI LUAR JAM", teks

    if mode_kontrol == "manual":
        teks = f"{nama} lolos verifikasi. Mode Manual: buka palang lewat tombol admin."
        _tahan_info_sementara("dikenali", "MODE MANUAL", teks, nama, 2.5, sekarang)
        _tahan_led_sementara("WAIT", 2.5, sekarang)
        picu_suara(
            "aksi_info",
            f"Wajah {nama} terdeteksi, mode manual aktif. Silakan tunggu admin membuka palang.",
            kunci=f"manual:{nama}",
            cooldown=8.0,
            prioritas="tinggi",
            sekarang=sekarang,
        )
        status.pelacak.reset()
        return False, "dikenali", "MODE MANUAL", teks

    st_pres = cfg.get("status_presensi", "belum_mulai")

    if st_pres == "belum_mulai":
        teks = f"{nama} dikenali (cos {skor_kemiripan:.2f}). Presensi belum dimulai admin."
        _tahan_info_sementara("menunggu", "BELUM MULAI", teks, nama, 2.5, sekarang)
        _tahan_led_sementara("WAIT", 2.5, sekarang)
        picu_suara(
            "terkunci",
            "Wajah terdeteksi, tetapi presensi belum dibuka. Silakan tunggu jadwal atau admin.",
            kunci="belum_mulai",
            cooldown=8.0,
            sekarang=sekarang,
        )
        status.pelacak.reset()
        return False, "menunggu", "BELUM MULAI", teks

    if sudah_hadir_sesi:
        kirim_perintah_buka()
        teks = f"{nama} sudah presensi — palang terbuka (izin keluar/masuk)."
        with status.kunci:
            status.teks_sukses_terakhir = teks
        picu_suara(
            "izin_keluar",
            f"Halo {nama}, palang terbuka.",
            kunci=f"izin:{nama}",
            cooldown=3.0,
            sekarang=sekarang,
        )
        status.pelacak.tandai_sukses(nama, sekarang)
        return True, "terbuka", "TERBUKA", teks

    if st_pres == "ditutup":
        teks = "Presensi sudah ditutup. Palang tidak terbuka otomatis."
        _tahan_info_sementara("ditolak", "PRESENSI DITUTUP", teks, nama, 2.5, sekarang)
        _tahan_led_sementara("DENY", 2.5, sekarang)
        picu_suara(
            "terkunci",
            "Presensi sudah ditutup, palang tidak dapat dibuka.",
            kunci="presensi_ditutup",
            cooldown=8.0,
            sekarang=sekarang,
        )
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
        picu_suara(
            "terbuka",
            f"Selamat datang {nama}, presensi berhasil, palang terbuka.",
            kunci=f"hadir:{nama}",
            cooldown=3.0,
            sekarang=sekarang,
        )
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
    teks = f"{nama} TERLAMBAT — Palang ditahan, menunggu ACC admin/dosen!"
    _tahan_info_sementara("dikenali", "TERLAMBAT / TUNGGU ACC", teks, nama, 3.5, sekarang)
    _tahan_led_sementara("LATE", 3.5, sekarang)
    picu_suara(
        "terlambat",
        f"Wajah terdeteksi, tetapi kamu terlambat, {nama}. Silakan tunggu persetujuan admin.",
        kunci=f"terlambat:{nama}",
        cooldown=10.0,
        sekarang=sekarang,
    )
    status.pelacak.reset()
    return False, "dikenali", "TERLAMBAT / TUNGGU ACC", teks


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
        0.62,
        (255, 255, 255),
        2,
    )


def loop_visi():
    pengklasifikasi_mata = ambil_pengklasifikasi_mata()
    clahe = buat_clahe()
    inisialisasi_sistem()
    sinkronkan_arduino(paksa=True)

    detektor_yunet, pengenal_sf, database_wajah = muat_model()
    net_antispoof = ambil_model_antispoof()
    with status.kunci:
        status.antispoof_tersedia = net_antispoof is not None
    if net_antispoof is not None:
        print("Model Anti-Spoofing MiniFASNetV2 ONNX aktif.")
    else:
        print("Model Anti-Spoofing tidak ditemukan; berjalan dengan kedip liveness saja.")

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
    hitung_tidak_dikenal = 0
    hitung_spoof = 0
    riwayat_skor_asli = []
    terakhir_rekam = 0.0
    waktu_terakhir_ada_wajah = time.time()
    terakhir_cek_jadwal = 0.0

    while True:
        sekarang = time.time()
        if sekarang - terakhir_cek_jadwal >= 1.0:
            evaluasi_jadwal_presensi(sekarang)
            terakhir_cek_jadwal = sekarang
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
            cfg_kini = dict(status.pengaturan)
            pintu_sedang_terbuka = sekarang < status.pintu_terbuka_hingga
            led_tahan_aktif = (
                status.led_tahan_state
                if sekarang < status.led_tahan_hingga
                else ""
            )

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
            hitung_tidak_dikenal = 0
            hitung_spoof = 0
            riwayat_skor_asli.clear()
            waktu_terakhir_ada_wajah = sekarang
            pelacak.reset(hapus_sukses=True)

        if kamera is None:
            with status.kunci:
                status.teks = (
                    f"Kamera {indeks_aktif} tidak bisa dibuka. "
                    "Admin dapat memilih kamera lain di Setingan Kamera."
                )
                status.badge_tipe = "ditolak"
                status.badge_label = "KAMERA GAGAL"
                status.nama = "-"
                status.skor_kemiripan = 0.0
                status.skor_keaslian = 0.0
                status.kedipan = 0
            kirim_status_led("OPEN" if pintu_sedang_terbuka else (led_tahan_aktif or "DENY"))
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

        frame_mentah = frame.copy()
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

        antispoof_aktif = bool(cfg_kini.get("antispoof_aktif", True)) and (
            net_antispoof is not None
        )
        ambang_antispoof = float(
            cfg_kini.get("ambang_antispoof", AMBANG_ANTISPOOF_DEFAULT)
        )

        teks = "Menunggu wajah..."
        badge_tipe = "menunggu"
        badge_label = "MENUNGGU"
        nama_saat_ini = "-"
        skor_saat_ini = 0.0
        skor_asli_saat_ini = 0.0
        kedipan_saat_ini = pelacak.kedipan

        if detektor_yunet is None or pengenal_sf is None:
            teks = "Model YuNet/SFace belum tersedia."
            badge_tipe = "ditolak"
            badge_label = "MODEL HILANG"
        elif mode == "daftar":
            kandidat_nama = None
            hitung_konfirmasi = 0
            hitung_tidak_dikenal = 0
            hitung_spoof = 0
            riwayat_skor_asli.clear()
            waktu_terakhir_ada_wajah = sekarang
            wajah_list = deteksi_wajah_yunet(detektor_yunet, frame_optimal)
            face_row, kotak = pilih_wajah_terbesar_yunet(
                wajah_list, lebar_frame, tinggi_frame
            )
            with status.kunci:
                hitung_sekarang = status.daftar_hitung
            badge_tipe = "dikenali"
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
                    picu_suara(
                        "aksi_sukses",
                        f"Pendaftaran wajah {daftar_nama} selesai. Silakan latih model.",
                        sekarang=sekarang,
                    )
            else:
                teks = (
                    f"Arahkan wajah untuk {daftar_nama}: "
                    f"{hitung_sekarang}/{JUMLAH_FOTO} foto"
                )
        elif pelacak.sedang_tampil_sukses(sekarang):
            waktu_terakhir_ada_wajah = sekarang
            nama_saat_ini = pelacak.nama_sukses
            teks = (
                teks_sukses_tahan
                or f"{pelacak.nama_sukses} dikenali, kedip OK. Palang terbuka."
            )
            badge_tipe = "terbuka"
            badge_label = "TERBUKA"
            kedipan_saat_ini = 1
        elif sekarang < tampil_info_hingga:
            waktu_terakhir_ada_wajah = sekarang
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
                waktu_terakhir_ada_wajah = sekarang
                x, y, w, h = kotak

                # Cek Passive Anti-Spoofing (MiniFASNetV2 ONNX) pada frame BGR asli
                terdeteksi_spoof = False
                if antispoof_aktif:
                    _, skor_frame_asli, _ = cek_keaslian_wajah_antispoof(
                        net_antispoof, frame_mentah, kotak, ambang=ambang_antispoof
                    )
                    riwayat_skor_asli.append(skor_frame_asli)
                    if len(riwayat_skor_asli) > 3:
                        riwayat_skor_asli.pop(0)
                    skor_asli_saat_ini = float(np.mean(riwayat_skor_asli))
                    if skor_asli_saat_ini < ambang_antispoof:
                        hitung_spoof += 1
                        if hitung_spoof >= 3:
                            terdeteksi_spoof = True
                    else:
                        hitung_spoof = 0

                if terdeteksi_spoof:
                    kandidat_nama = None
                    hitung_konfirmasi = 0
                    hitung_tidak_dikenal = 0
                    pelacak.reset()
                    cv2.rectangle(
                        frame, (x, y), (x + w, y + h), (0, 0, 255), 3
                    )
                    cv2.putText(
                        frame,
                        f"SPOOF/LAYAR | asli:{skor_asli_saat_ini:.2f}",
                        (x, max(58, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (0, 0, 255),
                        2,
                    )
                    teks = (
                        f"BAHAYA! Terdeteksi layar/video (keaslian {skor_asli_saat_ini:.2f} "
                        f"< {ambang_antispoof:.2f}). Gunakan wajah asli!"
                    )
                    badge_tipe = "ditolak"
                    badge_label = "SPOOF / BAHAYA"
                    _tahan_led_sementara("ALARM", 3.0, sekarang)
                    picu_suara(
                        "spoof",
                        "Peringatan bahaya! Terdeteksi video atau layar palsu. Gunakan wajah asli.",
                        cooldown=10.0,
                        prioritas="bahaya",
                        sekarang=sekarang,
                    )
                elif database_wajah:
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
                        hitung_tidak_dikenal = 0
                        if nama_cocok == kandidat_nama:
                            hitung_konfirmasi += 1
                        else:
                            kandidat_nama = nama_cocok
                            hitung_konfirmasi = 1

                        if (
                            pelacak.nama_aktif == nama_cocok
                            or hitung_konfirmasi >= MIN_FRAME_KONFIRMASI
                        ):
                            baru_mulai_kedip = pelacak.nama_aktif != nama_cocok
                            nama = nama_cocok
                            nama_saat_ini = nama
                            cv2.rectangle(
                                frame, (x, y), (x + w, y + h), (0, 255, 0), 2
                            )
                            lolos, sisa, gagal_waktu = pelacak.perbarui(
                                abu_clahe, (x, y, w, h), pengklasifikasi_mata, nama
                            )
                            kedipan_saat_ini = pelacak.kedipan
                            label_overlay = f"{nama} | cos:{skor_saat_ini:.2f} | kedip:{kedipan_saat_ini}"
                            if antispoof_aktif:
                                label_overlay += f" | asli:{skor_asli_saat_ini:.2f}"
                            cv2.putText(
                                frame,
                                label_overlay,
                                (x, max(58, y - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 0),
                                2,
                            )
                            if lolos:
                                ok_jpg, buf_jpg = cv2.imencode(".jpg", frame)
                                frame_jpg_bersih = (
                                    buf_jpg.tobytes() if ok_jpg else None
                                )
                                _, badge_tipe, badge_label, teks = (
                                    proses_verifikasi_lolos(
                                        nama,
                                        skor_saat_ini,
                                        frame_jpg_bersih,
                                        sekarang,
                                    )
                                )
                                kandidat_nama = None
                                hitung_konfirmasi = 0
                            elif gagal_waktu:
                                teks = "Liveness gagal. Foto atau wajah diam ditolak."
                                badge_tipe = "ditolak"
                                badge_label = "LIVENESS GAGAL"
                                _tahan_info_sementara(
                                    "ditolak",
                                    "LIVENESS GAGAL",
                                    teks,
                                    nama,
                                    2.5,
                                    sekarang,
                                )
                                _tahan_led_sementara("DENY", 2.5, sekarang)
                                picu_suara(
                                    "liveness_gagal",
                                    "Verifikasi gagal, silakan hadap kamera dan berkedip.",
                                    cooldown=8.0,
                                    sekarang=sekarang,
                                )
                                pelacak.reset()
                                kandidat_nama = None
                                hitung_konfirmasi = 0
                            else:
                                if baru_mulai_kedip:
                                    picu_suara(
                                        "minta_kedip",
                                        f"Wajah terdeteksi, halo {nama}, silakan berkedip.",
                                        kunci=f"kedip:{nama}",
                                        cooldown=8.0,
                                        jeda_global=3.5,
                                        prioritas="normal",
                                        sekarang=sekarang,
                                    )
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
                            badge_tipe = "dikenali"
                            badge_label = "MEMVERIFIKASI"
                    else:
                        kandidat_nama = None
                        hitung_konfirmasi = 0
                        hitung_tidak_dikenal += 1
                        pelacak.reset()
                        cv2.rectangle(
                            frame, (x, y), (x + w, y + h), (0, 0, 255), 2
                        )
                        cv2.putText(
                            frame,
                            f"Belum terdaftar | cos:{skor_saat_ini:.2f}",
                            (x, max(58, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (0, 0, 255),
                            2,
                        )
                        teks = f"PERINGATAN BAHAYA: Wajah tidak dikenal (cos {skor_saat_ini:.2f}). Silakan hubungi admin!"
                        badge_tipe = "ditolak"
                        badge_label = "BAHAYA / ASING"
                        if hitung_tidak_dikenal >= 7:
                            _tahan_led_sementara("ALARM", 3.0, sekarang)
                            picu_suara(
                                "belum_terdaftar",
                                "Peringatan bahaya! Wajah tidak dikenal dan belum terdaftar. Silakan hubungi admin.",
                                cooldown=12.0,
                                prioritas="bahaya",
                                sekarang=sekarang,
                            )
                else:
                    cv2.rectangle(
                        frame, (x, y), (x + w, y + h), (255, 165, 0), 2
                    )
                    teks = "Model belum dilatih. Admin perlu mendaftarkan wajah lalu latih model."
                    badge_label = "BELUM DILATIH"
            else:
                kandidat_nama = None
                hitung_konfirmasi = 0
                hitung_tidak_dikenal = 0
                hitung_spoof = 0
                riwayat_skor_asli.clear()
                pelacak.reset()
                # Pengingat suara jika tidak ada wajah terdeteksi saat presensi aktif
                if (
                    cfg_kini.get("status_presensi") == "aktif"
                    and cfg_kini.get("mode_kontrol", "otomatis") != "terkunci"
                    and (sekarang - waktu_terakhir_ada_wajah >= 15.0)
                ):
                    picu_suara(
                        "tidak_ada_wajah",
                        "Tidak ada wajah terdeteksi, silakan arahkan wajah ke kamera.",
                        cooldown=30.0,
                        jeda_global=6.0,
                        prioritas="rendah",
                        sekarang=sekarang,
                    )

        # Sinkronkan status 3 LED (Hijau=OPEN, Kuning=WAIT, Kuning+Merah=LATE, Merah=DENY, Merah Cepat=ALARM, Standby=IDLE)
        with status.kunci:
            pintu_sedang_terbuka = sekarang < status.pintu_terbuka_hingga
            led_tahan_aktif = (
                status.led_tahan_state
                if sekarang < status.led_tahan_hingga
                else ""
            )

        if pintu_sedang_terbuka or badge_tipe == "terbuka":
            target_led = "OPEN"
        elif led_tahan_aktif:
            target_led = led_tahan_aktif
        elif badge_label in ("BAHAYA / ASING", "SPOOF / BAHAYA"):
            target_led = "ALARM"
        elif badge_label == "TERLAMBAT / TUNGGU ACC":
            target_led = "LATE"
        elif badge_tipe == "ditolak":
            target_led = "DENY"
        elif badge_tipe == "dikenali":
            target_led = "WAIT"
        else:
            target_led = "IDLE"
        kirim_status_led(target_led)

        _gambar_hud_bar(frame, teks)
        sukses, jpg = cv2.imencode(".jpg", frame)
        if sukses:
            with status.kunci:
                status.frame_jpg = jpg.tobytes()
                status.frame_id += 1
                status.teks = teks
                status.badge_tipe = badge_tipe
                status.badge_label = badge_label
                status.nama = nama_saat_ini
                status.skor_kemiripan = skor_saat_ini
                status.skor_keaslian = skor_asli_saat_ini
                status.kedipan = kedipan_saat_ini
        time.sleep(0.03)


# ==================== RUTE HALAMAN (USER vs LOGIN vs ADMIN) ====================


@app.route("/")
def beranda_user():
    return render_template("user.html", sudah_admin=sudah_login_admin())


@app.route("/user")
def alias_user():
    return redirect(url_for("beranda_user"))


@app.route("/login", methods=["GET", "POST"])
def halaman_login():
    _, _, sudah_diatur = ambil_kredensial_admin()
    tujuan_next = _tujuan_redirect_aman(
        request.args.get("next") or request.form.get("next")
    )

    if sudah_login_admin() and request.method == "GET":
        return redirect(tujuan_next)

    error_pesan = ""
    if request.method == "POST":
        if request.is_json:
            data = request.get_json(silent=True) or {}
            username_in = str(data.get("username", "")).strip()
            password_in = str(data.get("password", ""))
        else:
            username_in = str(request.form.get("username", "")).strip()
            password_in = str(request.form.get("password", ""))

        admin_user, admin_pw, sudah_diatur = ambil_kredensial_admin()
        if not sudah_diatur:
            error_pesan = (
                "Akun Admin belum dikonfigurasi. Isi ADMIN_USER dan "
                "ADMIN_PASSWORD di file .env lokal terlebih dahulu."
            )
            if request.is_json:
                return jsonify({"ok": False, "pesan": error_pesan}), 503
        elif hmac.compare_digest(username_in, admin_user) and hmac.compare_digest(
            password_in, admin_pw
        ):
            session["admin_autentikasi"] = True
            session["admin_username"] = admin_user
            if request.is_json:
                return jsonify({"ok": True, "redirect": tujuan_next})
            return redirect(tujuan_next)
        else:
            error_pesan = "Username atau password Admin salah."
            if request.is_json:
                return jsonify({"ok": False, "pesan": error_pesan}), 401

    return render_template(
        "login.html",
        error_pesan=error_pesan,
        sudah_diatur=sudah_diatur,
        tujuan_next=tujuan_next,
    )


@app.route("/logout", methods=["GET", "POST"])
def logout_admin():
    session.clear()
    if request.is_json:
        return jsonify({"ok": True, "pesan": "Logout berhasil."})
    return redirect(url_for("beranda_user"))


@app.route("/admin")
@wajib_admin_halaman
def halaman_admin():
    return render_template(
        "dashboard.html", admin_username=session.get("admin_username", "Admin")
    )


@app.route("/admin/kontrol")
@wajib_admin_halaman
def halaman_admin_kontrol():
    return render_template(
        "kontrol.html", admin_username=session.get("admin_username", "Admin")
    )


@app.route("/kontrol")
def alias_kontrol():
    return redirect(url_for("halaman_admin_kontrol"))


# ==================== ENDPOINT PUBLIK (LAYAR USER) ====================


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
    is_admin = sudah_login_admin()
    _, _, admin_terkonfigurasi = ambil_kredensial_admin()

    with status.kunci:
        pintu_terbuka = sekarang < status.pintu_terbuka_hingga
        cfg = dict(status.pengaturan)
        led_efektif = status.led_state
        if pintu_terbuka:
            led_efektif = "OPEN"
        elif sekarang < status.led_tahan_hingga and status.led_tahan_state:
            led_efektif = status.led_tahan_state
        elif led_efektif == "OPEN":
            led_efektif = "IDLE"
        data = {
            "teks": status.teks,
            "badge_tipe": status.badge_tipe,
            "badge_label": status.badge_label,
            "nama": status.nama,
            "skor_kemiripan": round(status.skor_kemiripan, 3),
            "ambang_sface": AMBANG_COSINE_SFACE,
            "skor_keaslian": round(status.skor_keaslian, 3),
            "ambang_antispoof": float(
                cfg.get("ambang_antispoof", AMBANG_ANTISPOOF_DEFAULT)
            ),
            "antispoof_aktif": bool(cfg.get("antispoof_aktif", True))
            and status.antispoof_tersedia,
            "antispoof_tersedia": status.antispoof_tersedia,
            "kedipan": status.kedipan,
            "mode": status.mode,
            "daftar_nama": status.daftar_nama,
            "daftar_hitung": status.daftar_hitung,
            "jumlah_foto": JUMLAH_FOTO,
            "arduino": status.arduino,
            "pintu_terbuka": pintu_terbuka,
            "led_state": led_efektif,
            "waktu_mulai_sesi": status.waktu_mulai_sesi,
            "status_presensi": cfg.get("status_presensi", "belum_mulai"),
            "mode_kontrol": cfg.get("mode_kontrol", "otomatis"),
            "mode_terlambat": cfg.get("mode_terlambat", "menit"),
            "jam_batas_terlambat": cfg.get("jam_batas_terlambat", "08:00"),
            "jadwal_presensi_aktif": bool(cfg.get("jadwal_presensi_aktif", False)),
            "jam_buka_presensi": cfg.get("jam_buka_presensi", "07:00"),
            "jam_tutup_presensi": cfg.get("jam_tutup_presensi", "08:30"),
            "frame_id": status.frame_id,
            "suara_id": status.suara_id,
            "suara_tipe": status.suara_tipe,
            "suara_teks": status.suara_teks,
            "suara_prioritas": status.suara_prioritas,
            "is_admin": is_admin,
            "admin_terkonfigurasi": admin_terkonfigurasi,
        }
        if is_admin:
            antrean_list = [
                {
                    "nama": v["nama"],
                    "id_siswa": v["id_siswa"],
                    "skor": round(v["skor"], 3),
                    "waktu_minta": v["waktu_minta"],
                }
                for v in status.antrean_acc.values()
            ]
            data.update(
                {
                    "latih_pesan": status.latih_pesan,
                    "aksi_pesan": status.aksi_pesan,
                    "pengaturan": cfg,
                    "antrean_acc": antrean_list,
                    "telegram": telegram_layanan.info_status(),
                }
            )
    return jsonify(data)


@app.route("/api/log")
def api_log():
    batas = 50 if sudah_login_admin() else 8
    return jsonify(ambil_log_terbaru(limit=batas))


@app.route("/api/ringkasan")
def api_ringkasan():
    hasil = ringkasan_harian()
    if not sudah_login_admin():
        return jsonify(
            {
                "hadir": hasil.get("hadir", 0),
                "terlambat": hasil.get("terlambat", 0),
                "tidak_hadir": hasil.get("tidak_hadir", 0),
            }
        )
    return jsonify(hasil)


# ==================== ENDPOINT KHUSUS ADMIN (TERPROTEKSI) ====================


@app.route("/api/daftar", methods=["POST"])
@wajib_admin_api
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
    picu_suara(
        "aksi_info",
        f"Pendaftaran wajah {siswa['nama']} dimulai, silakan arahkan wajah ke kamera.",
    )
    return jsonify(
        {
            "pesan": f"Merekam {siswa['nama']} ({siswa['id_siswa']}) — 0/{JUMLAH_FOTO} foto...",
            "siswa": siswa,
        }
    )


@app.route("/api/daftar/batal", methods=["POST"])
@wajib_admin_api
def api_daftar_batal():
    with status.kunci:
        nama_batal = status.daftar_nama
        status.mode = "jalan"
        status.daftar_hitung = 0
        pesan = (
            f"Perekaman {nama_batal} dibatalkan."
            if nama_batal
            else "Perekaman dibatalkan."
        )
        status.latih_pesan = pesan
    picu_suara("aksi_info", "Pendaftaran wajah dibatalkan.")
    return jsonify({"pesan": pesan})


@app.route("/api/latih", methods=["POST"])
@wajib_admin_api
def api_latih():
    def kerja():
        pesan = latih_model_sface()
        sinkronkan_siswa_dari_dataset()
        with status.kunci:
            status.latih_pesan = pesan
        picu_suara("aksi_sukses", "Pelatihan model wajah selesai.")

    threading.Thread(target=kerja, daemon=True).start()
    picu_suara("aksi_info", "Memulai pelatihan model wajah.")
    return jsonify({"pesan": "Melatih model SFace..."})


@app.route("/api/buka", methods=["POST"])
@wajib_admin_api
def api_buka():
    with status.kunci:
        mode_kontrol = status.pengaturan.get("mode_kontrol", "otomatis")
    if mode_kontrol == "terkunci":
        pesan = "Mode Terkunci aktif. Ubah mode ke Otomatis atau Manual dulu untuk membuka palang."
        with status.kunci:
            status.aksi_pesan = pesan
        picu_suara("terkunci", "Palang sedang terkunci, ubah mode kontrol terlebih dahulu.")
        return jsonify({"pesan": pesan, "ok": False}), 403

    pesan = kirim_perintah_buka()
    with status.kunci:
        status.aksi_pesan = pesan
    picu_suara("terbuka", "Palang dibuka secara manual oleh admin.")
    return jsonify({"pesan": pesan, "ok": True})


@app.route("/api/presensi/mulai", methods=["POST"])
@wajib_admin_api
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
    pembaruan.update(
        {
            "status_presensi": "aktif",
            "sesi_aktif_id": sesi_baru,
            "waktu_mulai_presensi": waktu_baru,
        }
    )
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

    picu_suara("aksi_sukses", "Presensi dimulai, silakan arahkan wajah ke kamera.")
    return jsonify({"ok": True, "pesan": pesan, "pengaturan": cfg_baru})


@app.route("/api/presensi/tutup", methods=["POST"])
@wajib_admin_api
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
    picu_suara("aksi_info", "Presensi telah ditutup.")
    return jsonify({"ok": True, "pesan": pesan, "pengaturan": cfg_baru})


@app.route("/api/acc_terlambat", methods=["POST"])
@wajib_admin_api
def api_acc_terlambat():
    data = request.get_json(silent=True) or {}
    nama = str(data.get("nama", "")).strip()
    aksi = str(data.get("aksi", "")).strip().lower()
    if not nama or aksi not in ("acc", "tolak"):
        return (
            jsonify({"pesan": "Parameter nama dan aksi ('acc'/'tolak') wajib diisi."}),
            400,
        )

    with status.kunci:
        entri = status.antrean_acc.pop(nama, None)
        cfg = dict(status.pengaturan)

    if entri is None:
        return jsonify({"pesan": f"Tidak ada antrean ACC untuk {nama}."}), 404

    if aksi == "tolak":
        pesan = f"Izin masuk terlambat untuk {nama} ditolak."
        with status.kunci:
            status.aksi_pesan = pesan
        _tahan_info_sementara("ditolak", "DITOLAK", pesan, nama, 2.5)
        _tahan_led_sementara("DENY", 2.5)
        picu_suara("aksi_tolak", f"Izin masuk terlambat untuk {nama} ditolak.")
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

    picu_suara("terbuka", f"Izin masuk {nama} disetujui, palang terbuka.")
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
@wajib_admin_api
def api_reset_sesi():
    waktu_baru = reset_sesi_internal()
    pesan = f"Sesi direset. Mulai sesi: {waktu_baru}"
    with status.kunci:
        status.aksi_pesan = pesan
    picu_suara("aksi_info", "Sesi presensi telah direset.")
    return jsonify({"pesan": pesan, "waktu_mulai_sesi": waktu_baru})


@app.route("/api/hapus_log", methods=["POST"])
@app.route("/api/reset_log", methods=["POST"])
@wajib_admin_api
def api_hapus_log():
    hapus_semua_log_db()
    with status.kunci:
        status.tercatat_sesi = set()
        status.terakhir_absen.clear()
        status.antrean_acc.clear()
    pesan = "Semua log kehadiran berhasil dihapus dari database."
    picu_suara("aksi_info", "Semua log kehadiran telah dihapus.")
    return jsonify({"pesan": pesan, "terhapus": True})


@app.route("/api/setingan_kamera", methods=["GET"])
@wajib_admin_api
def api_get_setingan_kamera():
    with status.kunci:
        return jsonify(
            {
                "indeks": status.indeks_kamera,
                "lebar": status.lebar_kamera,
                "tinggi": status.tinggi_kamera,
                "resolusi": f"{status.lebar_kamera}x{status.tinggi_kamera}",
                "kecerahan": status.kecerahan_kamera,
            }
        )


@app.route("/api/setingan_kamera", methods=["POST"])
@wajib_admin_api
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
@wajib_admin_api
def api_get_pengaturan():
    with status.kunci:
        return jsonify(dict(status.pengaturan))


@app.route("/api/pengaturan", methods=["POST"])
@wajib_admin_api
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

    if "ambang_antispoof" in data:
        try:
            amb = round(
                max(0.15, min(0.95, float(data.get("ambang_antispoof", 0.50)))), 2
            )
            pembaruan["ambang_antispoof"] = amb
        except (TypeError, ValueError):
            return jsonify({"pesan": "Ambang anti-spoofing harus angka 0.15–0.95."}), 400

    for kunci_jam, default_jam in (
        ("jam_batas_terlambat", "08:00"),
        ("jam_buka_presensi", "07:00"),
        ("jam_tutup_presensi", "08:30"),
        ("jam_aktif_mulai", "06:00"),
        ("jam_aktif_selesai", "18:00"),
        ("jam_notif_mulai", "06:00"),
        ("jam_notif_selesai", "21:00"),
    ):
        if kunci_jam in data:
            pembaruan[kunci_jam] = validasi_hhmm(data.get(kunci_jam), default_jam)

    for kunci_bool in (
        "jadwal_presensi_aktif",
        "jadwal_tutup_kirim_rekap",
        "jam_aktif_aktif",
        "jam_notif_aktif",
        "telegram_kirim_foto_admin",
        "telegram_kirim_foto_wali",
        "antispoof_aktif",
    ):
        if kunci_bool in data:
            pembaruan[kunci_bool] = bool(data.get(kunci_bool))

    with status.kunci:
        cfg_lama = dict(status.pengaturan)
    jadwal_on = pembaruan.get(
        "jadwal_presensi_aktif", cfg_lama.get("jadwal_presensi_aktif", False)
    )
    jam_buka_cek = pembaruan.get(
        "jam_buka_presensi", cfg_lama.get("jam_buka_presensi", "07:00")
    )
    jam_tutup_cek = pembaruan.get(
        "jam_tutup_presensi", cfg_lama.get("jam_tutup_presensi", "08:30")
    )
    if jadwal_on and jam_buka_cek == jam_tutup_cek:
        return (
            jsonify(
                {"pesan": "Jam buka dan jam tutup presensi tidak boleh sama."}
            ),
            400,
        )

    cfg_baru = simpan_pengaturan(pembaruan)
    with status.kunci:
        status.pengaturan = cfg_baru
        pesan = f"Pengaturan tersimpan (Mode: {cfg_baru['mode_kontrol'].upper()})."
        status.aksi_pesan = pesan

    evaluasi_jadwal_presensi()
    with status.kunci:
        cfg_baru = dict(status.pengaturan)

    if "mode_kontrol" in pembaruan:
        picu_suara(
            "aksi_info",
            f"Mode kontrol pintu diubah ke {cfg_baru['mode_kontrol']}.",
            prioritas="tinggi",
        )
    else:
        picu_suara("aksi_sukses", "Pengaturan sistem berhasil disimpan.")
    return jsonify({"ok": True, "pesan": pesan, "pengaturan": cfg_baru})


@app.route("/api/tes_alarm", methods=["POST"])
@wajib_admin_api
def api_tes_alarm():
    """Menguji LED merah kedip cepat (ALARM) dan suara bahaya orang tidak dikenal."""
    sekarang = time.time()
    _tahan_led_sementara("ALARM", 3.5, sekarang)
    picu_suara(
        "belum_terdaftar",
        "Peringatan bahaya! Wajah tidak dikenal dan belum terdaftar. Silakan hubungi admin.",
        kunci=f"tes_alarm:{int(sekarang)}",
        cooldown=0.0,
        prioritas="bahaya",
        sekarang=sekarang,
    )
    pesan = "Uji alarm bahaya aktif (LED Merah kedip cepat + sirine laptop)."
    with status.kunci:
        status.aksi_pesan = pesan
        suara_id_kini = status.suara_id
    return jsonify({"ok": True, "pesan": pesan, "suara_id": suara_id_kini})


@app.route("/api/siswa", methods=["GET"])
@wajib_admin_api
def api_get_siswa():
    return jsonify(daftar_semua_siswa(hanya_aktif=False))


@app.route("/api/siswa", methods=["POST"])
@wajib_admin_api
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
    return jsonify(
        {"ok": True, "pesan": f"Data {siswa['nama']} tersimpan.", "siswa": siswa}
    )


@app.route("/api/telegram/penerima", methods=["GET"])
@wajib_admin_api
def api_get_penerima_telegram():
    return jsonify(ambil_penerima_telegram())


@app.route("/api/telegram/penerima", methods=["POST"])
@wajib_admin_api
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
    return jsonify(
        {"ok": True, "pesan": "Penerima Telegram tersimpan.", "penerima": hasil}
    )


@app.route("/api/telegram/penerima/<chat_id>", methods=["DELETE"])
@wajib_admin_api
def api_delete_penerima_telegram(chat_id):
    hapus_penerima_telegram(chat_id)
    return jsonify({"ok": True, "pesan": f"Chat ID {chat_id} dihapus."})


@app.route("/api/telegram/tes", methods=["POST"])
@wajib_admin_api
def api_telegram_tes():
    data = request.get_json(silent=True) or {}
    hasil = telegram_layanan.kirim_tes(chat_id=data.get("chat_id"))
    kode = 200 if hasil["ok"] else 400
    return jsonify(hasil), kode


@app.route("/api/telegram/rekap", methods=["POST"])
@wajib_admin_api
def api_telegram_rekap():
    hasil = telegram_layanan.kirim_rekap_harian()
    kode = 200 if hasil["ok"] else 400
    return jsonify(hasil), kode


inisialisasi_sistem()

if __name__ == "__main__":
    inisialisasi_sistem()
    threading.Thread(target=loop_visi, daemon=True).start()
    print("Buka http://localhost:5000 (Layar User) atau http://localhost:5000/login (Admin).")
    app.run(host="127.0.0.1", port=5000, threaded=True)
