# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import json
import os
import re
import sqlite3
import time

from inti_visi import BERKAS_DB, BERKAS_LABEL, FOLDER_DATASET

PENGATURAN_DEFAULT = {
    "mode_kontrol": "otomatis",  # otomatis | manual | terkunci
    "status_presensi": "belum_mulai",  # belum_mulai | aktif | ditutup
    "sesi_aktif_id": "",
    "waktu_mulai_presensi": "",
    "mode_terlambat": "menit",  # menit | jam
    "toleransi_terlambat_menit": 15,
    "jam_batas_terlambat": "08:00",
    "jadwal_presensi_aktif": False,
    "jam_buka_presensi": "07:00",
    "jam_tutup_presensi": "08:30",
    "jadwal_tutup_kirim_rekap": False,
    "jadwal_slot_terakhir": "",
    "jam_aktif_aktif": False,
    "jam_aktif_mulai": "06:00",
    "jam_aktif_selesai": "18:00",
    "jam_notif_aktif": False,
    "jam_notif_mulai": "06:00",
    "jam_notif_selesai": "21:00",
    "telegram_kirim_foto_admin": True,
    "telegram_kirim_foto_wali": True,
    "antispoof_aktif": True,
    "ambang_antispoof": 0.50,
}


def muat_env_lokal(path_env=".env"):
    """Memuat pasangan KEY=VALUE dari berkas .env lokal ke os.environ tanpa menimpa yang sudah ada."""
    if not os.path.exists(path_env):
        return
    try:
        with open(path_env, "r", encoding="utf-8") as f:
            for baris in f:
                teks = baris.strip()
                if not teks or teks.startswith("#") or "=" not in teks:
                    continue
                kunci, nilai = teks.split("=", 1)
                kunci = kunci.strip()
                nilai = nilai.strip().strip('"').strip("'")
                if kunci and kunci not in os.environ:
                    os.environ[kunci] = nilai
    except OSError:
        pass


def bersihkan_nama_pengguna(nama):
    """Membersihkan nama untuk folder dataset agar aman dari karakter path berbahaya."""
    nama = re.sub(r"\s+", " ", str(nama or "")).strip()
    nama = re.sub(r'[<>:"/\\|?*]+', "", nama)
    nama = nama.replace("..", "")
    return nama.strip(" .")


def _koneksi(db_path=None):
    target = BERKAS_DB if db_path is None else db_path
    kon = sqlite3.connect(target, timeout=10)
    kon.row_factory = sqlite3.Row
    return kon


def _kolom_tabel(kon, nama_tabel):
    baris = kon.execute(f"PRAGMA table_info({nama_tabel})").fetchall()
    return {b["name"] for b in baris}


def siapkan_database(db_path=None):
    """Menyiapkan seluruh tabel SQLite dan migrasi kolom tambahan secara aman."""
    kon = _koneksi(db_path)
    try:
        kon.execute(
            "CREATE TABLE IF NOT EXISTS absensi ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "nama TEXT, waktu TEXT, status TEXT)"
        )
        kolom_absensi = _kolom_tabel(kon, "absensi")
        if "id_siswa" not in kolom_absensi:
            kon.execute("ALTER TABLE absensi ADD COLUMN id_siswa TEXT DEFAULT ''")
        if "skor" not in kolom_absensi:
            kon.execute("ALTER TABLE absensi ADD COLUMN skor REAL DEFAULT 0.0")
        if "sesi_id" not in kolom_absensi:
            kon.execute("ALTER TABLE absensi ADD COLUMN sesi_id TEXT DEFAULT ''")

        kon.execute(
            "CREATE TABLE IF NOT EXISTS siswa ("
            "id_siswa TEXT PRIMARY KEY, "
            "nama TEXT UNIQUE NOT NULL, "
            "folder_dataset TEXT NOT NULL, "
            "pin_daftar TEXT DEFAULT '', "
            "aktif INTEGER DEFAULT 1, "
            "dibuat_pada TEXT)"
        )

        kon.execute(
            "CREATE TABLE IF NOT EXISTS penerima_telegram ("
            "chat_id TEXT PRIMARY KEY, "
            "peran TEXT NOT NULL, "
            "id_siswa TEXT DEFAULT '', "
            "nama_tampil TEXT DEFAULT '', "
            "kirim_foto INTEGER DEFAULT 1, "
            "aktif INTEGER DEFAULT 1, "
            "dibuat_pada TEXT)"
        )

        kon.execute(
            "CREATE TABLE IF NOT EXISTS pengaturan ("
            "kunci TEXT PRIMARY KEY, "
            "nilai TEXT NOT NULL)"
        )

        for k, v in PENGATURAN_DEFAULT.items():
            kon.execute(
                "INSERT OR IGNORE INTO pengaturan (kunci, nilai) VALUES (?, ?)",
                (k, json.dumps(v)),
            )

        kon.commit()
        sinkronkan_siswa_dari_dataset(db_path=db_path, kon=kon)
    finally:
        kon.close()


def _buat_id_siswa_otomatis(kon, indeks_awal=1):
    sudah_ada = {
        b["id_siswa"]
        for b in kon.execute("SELECT id_siswa FROM siswa").fetchall()
    }
    nomor = max(1, indeks_awal)
    while True:
        kandidat = f"PPVR-{nomor:03d}"
        if kandidat not in sudah_ada:
            return kandidat
        nomor += 1


def sinkronkan_siswa_dari_dataset(db_path=None, kon=None):
    """Memastikan setiap folder wajah di dataset/ memiliki entri di tabel siswa."""
    tutup = False
    if kon is None:
        kon = _koneksi(db_path)
        tutup = True
    try:
        nama_list = []
        if os.path.isdir(FOLDER_DATASET):
            for item in sorted(os.listdir(FOLDER_DATASET)):
                if os.path.isdir(os.path.join(FOLDER_DATASET, item)):
                    nama_list.append(item)
        if not nama_list and os.path.exists(BERKAS_LABEL):
            try:
                with open(BERKAS_LABEL, "r", encoding="utf-8") as f:
                    data = json.load(f)
                nama_list = sorted(set(data.values()))
            except Exception:
                pass

        sekarang = time.strftime("%Y-%m-%d %H:%M:%S")
        for idx, nama in enumerate(nama_list, start=1):
            ada = kon.execute(
                "SELECT id_siswa FROM siswa WHERE LOWER(nama) = LOWER(?)",
                (nama,),
            ).fetchone()
            if ada is None:
                id_baru = _buat_id_siswa_otomatis(kon, idx)
                aktif_default = 0 if nama.lower() == "who" else 1
                kon.execute(
                    "INSERT INTO siswa (id_siswa, nama, folder_dataset, pin_daftar, aktif, dibuat_pada) "
                    "VALUES (?, ?, ?, '', ?, ?)",
                    (id_baru, nama, nama, aktif_default, sekarang),
                )
        kon.commit()
    finally:
        if tutup:
            kon.close()


def ambil_semua_pengaturan(db_path=None):
    hasil = dict(PENGATURAN_DEFAULT)
    kon = _koneksi(db_path)
    try:
        baris = kon.execute("SELECT kunci, nilai FROM pengaturan").fetchall()
        for b in baris:
            try:
                hasil[b["kunci"]] = json.loads(b["nilai"])
            except Exception:
                hasil[b["kunci"]] = b["nilai"]
    finally:
        kon.close()
    return hasil


def simpan_pengaturan(pembaruan, db_path=None):
    """Menyimpan dictionary pengaturan ke tabel SQLite pengaturan."""
    if not pembaruan:
        return ambil_semua_pengaturan(db_path)
    kon = _koneksi(db_path)
    try:
        for k, v in pembaruan.items():
            if k not in PENGATURAN_DEFAULT:
                continue
            kon.execute(
                "INSERT INTO pengaturan (kunci, nilai) VALUES (?, ?) "
                "ON CONFLICT(kunci) DO UPDATE SET nilai = excluded.nilai",
                (k, json.dumps(v)),
            )
        kon.commit()
    finally:
        kon.close()
    return ambil_semua_pengaturan(db_path)


def cek_jam_dalam_rentang(jam_sekarang_hhmm, mulai_hhmm, selesai_hhmm):
    """Mengecek apakah jam HH:MM berada dalam rentang [mulai, selesai] (mendukung lintas tengah malam)."""
    if not mulai_hhmm or not selesai_hhmm:
        return True
    if mulai_hhmm <= selesai_hhmm:
        return mulai_hhmm <= jam_sekarang_hhmm <= selesai_hhmm
    return jam_sekarang_hhmm >= mulai_hhmm or jam_sekarang_hhmm <= selesai_hhmm


def validasi_hhmm(nilai, default="08:00"):
    teks = str(nilai or "").strip()
    if re.match(r"^([01]\d|2[0-3]):[0-5]\d$", teks):
        return teks
    return default


def hitung_status_kehadiran(pengaturan, waktu_epoch=None):
    """Menentukan status HADIR atau TERLAMBAT berdasarkan pengaturan aktif."""
    if waktu_epoch is None:
        waktu_epoch = time.time()
    mode = pengaturan.get("mode_terlambat", "menit")

    if mode == "jam":
        batas_hhmm = validasi_hhmm(pengaturan.get("jam_batas_terlambat"), "08:00")
        sekarang_hhmm = time.strftime("%H:%M", time.localtime(waktu_epoch))
        return "TERLAMBAT" if sekarang_hhmm > batas_hhmm else "HADIR"

    toleransi = int(pengaturan.get("toleransi_terlambat_menit", 15) or 0)
    mulai_str = pengaturan.get("waktu_mulai_presensi", "")
    if not mulai_str or toleransi <= 0:
        return "HADIR"
    try:
        mulai_epoch = time.mktime(time.strptime(mulai_str, "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return "HADIR"
    selisih_detik = waktu_epoch - mulai_epoch
    return "TERLAMBAT" if selisih_detik > toleransi * 60 else "HADIR"


def daftarkan_atau_perbarui_siswa(nama, id_siswa="", pin_daftar="", aktif=1, db_path=None):
    nama_bersih = bersihkan_nama_pengguna(nama)
    if not nama_bersih:
        raise ValueError("Nama siswa tidak valid.")

    kon = _koneksi(db_path)
    try:
        sekarang = time.strftime("%Y-%m-%d %H:%M:%S")
        ada_nama = kon.execute(
            "SELECT * FROM siswa WHERE LOWER(nama) = LOWER(?)",
            (nama_bersih,),
        ).fetchone()
        id_bersih = re.sub(r"[^A-Za-z0-9_.-]+", "", str(id_siswa or "").strip())

        if ada_nama is not None:
            id_final = id_bersih or ada_nama["id_siswa"]
            if id_bersih and id_bersih != ada_nama["id_siswa"]:
                bentrok = kon.execute(
                    "SELECT nama FROM siswa WHERE id_siswa = ?", (id_bersih,)
                ).fetchone()
                if bentrok is not None:
                    raise ValueError(f"ID {id_bersih} sudah dipakai oleh {bentrok['nama']}.")
                kon.execute(
                    "UPDATE penerima_telegram SET id_siswa = ? WHERE id_siswa = ?",
                    (id_bersih, ada_nama["id_siswa"]),
                )
                kon.execute(
                    "UPDATE absensi SET id_siswa = ? WHERE id_siswa = ?",
                    (id_bersih, ada_nama["id_siswa"]),
                )
            kon.execute(
                "UPDATE siswa SET id_siswa = ?, pin_daftar = ?, aktif = ? WHERE LOWER(nama) = LOWER(?)",
                (id_final, str(pin_daftar or "").strip(), int(bool(aktif)), nama_bersih),
            )
        else:
            id_final = id_bersih or _buat_id_siswa_otomatis(kon)
            bentrok = kon.execute(
                "SELECT nama FROM siswa WHERE id_siswa = ?", (id_final,)
            ).fetchone()
            if bentrok is not None:
                raise ValueError(f"ID {id_final} sudah dipakai oleh {bentrok['nama']}.")
            kon.execute(
                "INSERT INTO siswa (id_siswa, nama, folder_dataset, pin_daftar, aktif, dibuat_pada) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    id_final,
                    nama_bersih,
                    nama_bersih,
                    str(pin_daftar or "").strip(),
                    int(bool(aktif)),
                    sekarang,
                ),
            )
        kon.commit()
        baris = kon.execute(
            "SELECT * FROM siswa WHERE LOWER(nama) = LOWER(?)",
            (nama_bersih,),
        ).fetchone()
        return dict(baris)
    finally:
        kon.close()


def ambil_siswa_by_nama(nama, db_path=None):
    kon = _koneksi(db_path)
    try:
        baris = kon.execute(
            "SELECT * FROM siswa WHERE LOWER(nama) = LOWER(?)",
            (str(nama or "").strip(),),
        ).fetchone()
        return dict(baris) if baris else None
    finally:
        kon.close()


def ambil_siswa_by_id(id_siswa, db_path=None):
    kon = _koneksi(db_path)
    try:
        baris = kon.execute(
            "SELECT * FROM siswa WHERE LOWER(id_siswa) = LOWER(?)",
            (str(id_siswa or "").strip(),),
        ).fetchone()
        return dict(baris) if baris else None
    finally:
        kon.close()


def daftar_semua_siswa(hanya_aktif=False, db_path=None):
    kon = _koneksi(db_path)
    try:
        sql = "SELECT * FROM siswa"
        if hanya_aktif:
            sql += " WHERE aktif = 1"
        sql += " ORDER BY nama ASC"
        return [dict(b) for b in kon.execute(sql).fetchall()]
    finally:
        kon.close()


def catat_kehadiran_db(nama, status_hadir="HADIR", skor=0.0, sesi_id="", db_path=None):
    siswa = ambil_siswa_by_nama(nama, db_path=db_path)
    id_siswa = siswa["id_siswa"] if siswa else ""
    waktu = time.strftime("%Y-%m-%d %H:%M:%S")
    kon = _koneksi(db_path)
    try:
        kon.execute(
            "INSERT INTO absensi (nama, waktu, status, id_siswa, skor, sesi_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (nama, waktu, status_hadir, id_siswa, float(skor or 0.0), str(sesi_id or "")),
        )
        kon.commit()
    finally:
        kon.close()
    return {"nama": nama, "id_siswa": id_siswa, "waktu": waktu, "status": status_hadir}


def sudah_absen_hari_ini(nama, tanggal=None, sesi_id=None, db_path=None):
    if tanggal is None:
        tanggal = time.strftime("%Y-%m-%d")
    kon = _koneksi(db_path)
    try:
        if sesi_id:
            baris = kon.execute(
                "SELECT id FROM absensi WHERE LOWER(nama) = LOWER(?) AND sesi_id = ? LIMIT 1",
                (nama, sesi_id),
            ).fetchone()
        else:
            baris = kon.execute(
                "SELECT id FROM absensi WHERE LOWER(nama) = LOWER(?) AND substr(waktu, 1, 10) = ? LIMIT 1",
                (nama, tanggal),
            ).fetchone()
        return baris is not None
    finally:
        kon.close()


def ambil_nama_tercatat_sesi(sesi_id, db_path=None):
    """Mengembalikan himpunan nama siswa yang sudah tercatat pada sesi tertentu."""
    if not sesi_id:
        return set()
    kon = _koneksi(db_path)
    try:
        baris = kon.execute(
            "SELECT DISTINCT nama FROM absensi WHERE sesi_id = ?",
            (str(sesi_id),),
        ).fetchall()
        return {b["nama"] for b in baris if b["nama"]}
    finally:
        kon.close()


def ambil_log_terbaru(limit=30, tanggal=None, db_path=None):
    kon = _koneksi(db_path)
    try:
        if tanggal:
            baris = kon.execute(
                "SELECT a.id, a.nama, COALESCE(NULLIF(a.id_siswa, ''), s.id_siswa, '-') AS id_siswa, "
                "a.waktu, a.status, COALESCE(a.skor, 0.0) AS skor "
                "FROM absensi a LEFT JOIN siswa s ON LOWER(a.nama) = LOWER(s.nama) "
                "WHERE substr(a.waktu, 1, 10) = ? "
                "ORDER BY a.id DESC LIMIT ?",
                (tanggal, limit),
            ).fetchall()
        else:
            baris = kon.execute(
                "SELECT a.id, a.nama, COALESCE(NULLIF(a.id_siswa, ''), s.id_siswa, '-') AS id_siswa, "
                "a.waktu, a.status, COALESCE(a.skor, 0.0) AS skor "
                "FROM absensi a LEFT JOIN siswa s ON LOWER(a.nama) = LOWER(s.nama) "
                "ORDER BY a.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(b) for b in baris]
    finally:
        kon.close()


def hapus_semua_log_db(db_path=None):
    kon = _koneksi(db_path)
    try:
        kon.execute("DELETE FROM absensi")
        try:
            kon.execute("DELETE FROM sqlite_sequence WHERE name='absensi'")
        except sqlite3.OperationalError:
            pass
        kon.commit()
    finally:
        kon.close()


def ringkasan_harian(tanggal=None, db_path=None):
    """Menghitung rekap kehadiran unik per siswa untuk tanggal tertentu."""
    if tanggal is None:
        tanggal = time.strftime("%Y-%m-%d")
    kon = _koneksi(db_path)
    try:
        siswa_aktif = [
            dict(b)
            for b in kon.execute(
                "SELECT id_siswa, nama FROM siswa WHERE aktif = 1 ORDER BY nama ASC"
            ).fetchall()
        ]
        catatan_hari_ini = kon.execute(
            "SELECT nama, waktu, status, id_siswa FROM absensi "
            "WHERE substr(waktu, 1, 10) = ? ORDER BY id ASC",
            (tanggal,),
        ).fetchall()

        per_nama = {}
        for c in catatan_hari_ini:
            kunci = c["nama"].lower()
            if kunci not in per_nama:
                per_nama[kunci] = {
                    "nama": c["nama"],
                    "id_siswa": c["id_siswa"] or "-",
                    "waktu": c["waktu"],
                    "status": c["status"],
                }

        daftar_hadir = []
        daftar_belum = []
        jumlah_hadir = 0
        jumlah_terlambat = 0
        nama_terdaftar = set()

        for s in siswa_aktif:
            kunci = s["nama"].lower()
            nama_terdaftar.add(kunci)
            if kunci in per_nama:
                item = dict(per_nama[kunci])
                item["id_siswa"] = s["id_siswa"]
                daftar_hadir.append(item)
                if item["status"] == "TERLAMBAT":
                    jumlah_terlambat += 1
                else:
                    jumlah_hadir += 1
            else:
                daftar_belum.append({
                    "id_siswa": s["id_siswa"],
                    "nama": s["nama"],
                    "status": "TIDAK HADIR",
                    "waktu": "-",
                })

        for kunci, item in per_nama.items():
            if kunci not in nama_terdaftar:
                daftar_hadir.append(item)
                if item["status"] == "TERLAMBAT":
                    jumlah_terlambat += 1
                else:
                    jumlah_hadir += 1

        return {
            "tanggal": tanggal,
            "total_siswa": len(siswa_aktif),
            "hadir": jumlah_hadir,
            "terlambat": jumlah_terlambat,
            "tidak_hadir": len(daftar_belum),
            "daftar_hadir": daftar_hadir,
            "daftar_belum": daftar_belum,
        }
    finally:
        kon.close()


def simpan_penerima_telegram(
    chat_id,
    peran,
    id_siswa="",
    nama_tampil="",
    kirim_foto=1,
    aktif=1,
    db_path=None,
):
    chat_str = str(chat_id or "").strip()
    peran_str = str(peran or "").strip().lower()
    if not chat_str or not re.match(r"^-?\d+$", chat_str):
        raise ValueError("Chat ID Telegram harus berupa angka.")
    if peran_str not in ("admin", "dosen", "wali", "grup"):
        raise ValueError("Peran harus admin, dosen, wali, atau grup.")

    id_siswa_str = str(id_siswa or "").strip()
    if peran_str == "wali" and not id_siswa_str:
        raise ValueError("Peran wali wajib terhubung ke ID siswa.")
    if peran_str in ("dosen", "grup"):
        kirim_foto = 0

    sekarang = time.strftime("%Y-%m-%d %H:%M:%S")
    kon = _koneksi(db_path)
    try:
        kon.execute(
            "INSERT INTO penerima_telegram "
            "(chat_id, peran, id_siswa, nama_tampil, kirim_foto, aktif, dibuat_pada) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET "
            "peran = excluded.peran, id_siswa = excluded.id_siswa, "
            "nama_tampil = excluded.nama_tampil, kirim_foto = excluded.kirim_foto, "
            "aktif = excluded.aktif",
            (
                chat_str,
                peran_str,
                id_siswa_str,
                str(nama_tampil or "").strip(),
                int(bool(kirim_foto)),
                int(bool(aktif)),
                sekarang,
            ),
        )
        kon.commit()
        baris = kon.execute(
            "SELECT * FROM penerima_telegram WHERE chat_id = ?", (chat_str,)
        ).fetchone()
        return dict(baris)
    finally:
        kon.close()


def hapus_penerima_telegram(chat_id, db_path=None):
    kon = _koneksi(db_path)
    try:
        kon.execute(
            "DELETE FROM penerima_telegram WHERE chat_id = ?",
            (str(chat_id or "").strip(),),
        )
        kon.commit()
    finally:
        kon.close()


def ambil_penerima_telegram(chat_id=None, db_path=None):
    kon = _koneksi(db_path)
    try:
        if chat_id is not None:
            baris = kon.execute(
                "SELECT * FROM penerima_telegram WHERE chat_id = ?",
                (str(chat_id).strip(),),
            ).fetchone()
            return dict(baris) if baris else None
        baris = kon.execute(
            "SELECT p.*, COALESCE(s.nama, '') AS nama_siswa "
            "FROM penerima_telegram p "
            "LEFT JOIN siswa s ON LOWER(p.id_siswa) = LOWER(s.id_siswa) "
            "ORDER BY p.peran ASC, p.chat_id ASC"
        ).fetchall()
        return [dict(b) for b in baris]
    finally:
        kon.close()
