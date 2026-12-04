# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import io
import os
import threading
import time

try:
    import requests
except ImportError:
    requests = None

from penyimpanan import (
    ambil_penerima_telegram,
    ambil_semua_pengaturan,
    ambil_siswa_by_id,
    cek_jam_dalam_rentang,
    muat_env_lokal,
    ringkasan_harian,
)


class LayananTelegram:
    """Mengelola notifikasi Telegram 1 arah (teks & foto) secara non-blocking."""

    def __init__(self):
        self._kunci = threading.Lock()
        self._status_terakhir = "Belum aktif"

    def ambil_token(self):
        muat_env_lokal()
        return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()

    def ambil_admin_env(self):
        muat_env_lokal()
        return os.environ.get("TELEGRAM_ADMIN_CHAT_ID", "").strip()

    def siap(self):
        return requests is not None and bool(self.ambil_token())

    def info_status(self):
        token = self.ambil_token()
        with self._kunci:
            catatan = self._status_terakhir
        if not requests:
            catatan = "Pustaka requests belum terpasang"
        elif not token:
            catatan = "Mode lokal tanpa token .env"
        elif catatan == "Belum aktif":
            catatan = "Siap kirim notifikasi 1 arah"
        return {
            "requests_tersedia": requests is not None,
            "token_terisi": bool(token),
            "admin_env_terisi": bool(self.ambil_admin_env()),
            "mode": "1-arah",
            "catatan": catatan,
        }

    def _url(self, metode):
        return f"https://api.telegram.org/bot{self.ambil_token()}/{metode}"

    def _set_catatan(self, teks):
        with self._kunci:
            self._status_terakhir = teks

    def kirim_teks(self, chat_id, teks):
        if not self.siap():
            return False
        try:
            resp = requests.post(
                self._url("sendMessage"),
                json={"chat_id": str(chat_id), "text": teks},
                timeout=6,
            )
            if not resp.ok:
                self._set_catatan(f"Telegram HTTP {resp.status_code}")
            return resp.ok
        except Exception as e:
            self._set_catatan(f"Gagal kirim pesan: {e}")
            return False

    def kirim_foto(self, chat_id, jpg_bytes, caption):
        if not self.siap():
            return False
        if not jpg_bytes:
            return self.kirim_teks(chat_id, caption)
        try:
            berkas = {
                "photo": ("wajah.jpg", io.BytesIO(jpg_bytes), "image/jpeg")
            }
            resp = requests.post(
                self._url("sendPhoto"),
                data={"chat_id": str(chat_id), "caption": caption},
                files=berkas,
                timeout=10,
            )
            if not resp.ok:
                self._set_catatan(f"Telegram HTTP {resp.status_code}")
            return resp.ok
        except Exception as e:
            self._set_catatan(f"Gagal kirim foto: {e}")
            return False

    def _daftar_penerima_aktif(self):
        penerima = [p for p in ambil_penerima_telegram() if p.get("aktif")]
        admin_env = self.ambil_admin_env()
        if admin_env and not any(p["chat_id"] == admin_env for p in penerima):
            penerima.append(
                {
                    "chat_id": admin_env,
                    "peran": "admin",
                    "id_siswa": "",
                    "nama_tampil": "Admin (.env)",
                    "kirim_foto": 1,
                    "aktif": 1,
                }
            )
        return penerima

    def _dalam_jam_notif(self, pengaturan):
        if not pengaturan.get("jam_notif_aktif"):
            return True
        jam_kini = time.strftime("%H:%M")
        return cek_jam_dalam_rentang(
            jam_kini,
            pengaturan.get("jam_notif_mulai", "06:00"),
            pengaturan.get("jam_notif_selesai", "21:00"),
        )

    def kirim_notifikasi_akses_async(
        self, nama, id_siswa, waktu, status_hadir, skor=0.0, frame_jpg=None
    ):
        """Mengirim notifikasi akses/presensi di thread latar belakang tanpa memblokir kamera."""
        if not self.siap():
            return

        salinan_jpg = bytes(frame_jpg) if frame_jpg else None

        def tugas():
            try:
                pengaturan = ambil_semua_pengaturan()
                if not self._dalam_jam_notif(pengaturan):
                    return

                penerima = self._daftar_penerima_aktif()
                if not penerima:
                    return

                jam_saja = waktu.split(" ")[1] if " " in waktu else waktu
                label_id = f" ({id_siswa})" if id_siswa else ""
                pesan_lengkap = (
                    f"Palang dibuka untuk {nama}{label_id}\n"
                    f"Waktu: {jam_saja} WIB\n"
                    f"Status: {status_hadir}\n"
                    f"Skor SFace: {skor:.2f}"
                )
                pesan_wali = (
                    f"Info Kehadiran: {nama}{label_id}\n"
                    f"Masuk kelas pada {jam_saja} WIB\n"
                    f"Status: {status_hadir}"
                )
                pesan_dosen = (
                    f"[Absensi] {nama}{label_id} — {status_hadir} ({jam_saja} WIB)"
                )

                foto_admin_ok = bool(pengaturan.get("telegram_kirim_foto_admin", True))
                foto_wali_ok = bool(pengaturan.get("telegram_kirim_foto_wali", True))

                terkirim = 0
                for p in penerima:
                    peran = p["peran"]
                    cid = p["chat_id"]
                    if peran == "admin":
                        if foto_admin_ok and p.get("kirim_foto") and salinan_jpg:
                            ok = self.kirim_foto(cid, salinan_jpg, pesan_lengkap)
                        else:
                            ok = self.kirim_teks(cid, pesan_lengkap)
                        if ok:
                            terkirim += 1
                    elif peran == "wali":
                        if (
                            id_siswa
                            and p.get("id_siswa", "").lower() == id_siswa.lower()
                        ):
                            if foto_wali_ok and p.get("kirim_foto") and salinan_jpg:
                                ok = self.kirim_foto(cid, salinan_jpg, pesan_wali)
                            else:
                                ok = self.kirim_teks(cid, pesan_wali)
                            if ok:
                                terkirim += 1
                    elif peran == "dosen":
                        if self.kirim_teks(cid, pesan_dosen):
                            terkirim += 1

                if terkirim > 0:
                    self._set_catatan(f"Notif terkirim ke {terkirim} penerima ({jam_saja})")
            except Exception as e:
                self._set_catatan(f"Error notif async: {e}")

        threading.Thread(target=tugas, daemon=True).start()

    def kirim_notifikasi_terlambat_async(
        self, nama, id_siswa, waktu, skor=0.0, frame_jpg=None
    ):
        """Mengirim peringatan ke admin/dosen bahwa siswa terlambat menunggu ACC di dashboard."""
        if not self.siap():
            return

        salinan_jpg = bytes(frame_jpg) if frame_jpg else None

        def tugas():
            try:
                pengaturan = ambil_semua_pengaturan()
                if not self._dalam_jam_notif(pengaturan):
                    return

                penerima = self._daftar_penerima_aktif()
                if not penerima:
                    return

                jam_saja = waktu.split(" ")[1] if " " in waktu else waktu
                label_id = f" ({id_siswa})" if id_siswa else ""
                pesan = (
                    f"[Menunggu ACC] {nama}{label_id} datang terlambat ({jam_saja} WIB).\n"
                    f"Skor SFace: {skor:.2f}\n"
                    "Palang ditahan — menunggu ACC guru/dosen di dashboard."
                )
                foto_admin_ok = bool(pengaturan.get("telegram_kirim_foto_admin", True))

                terkirim = 0
                for p in penerima:
                    peran = p["peran"]
                    cid = p["chat_id"]
                    if peran == "admin":
                        if foto_admin_ok and p.get("kirim_foto") and salinan_jpg:
                            ok = self.kirim_foto(cid, salinan_jpg, pesan)
                        else:
                            ok = self.kirim_teks(cid, pesan)
                        if ok:
                            terkirim += 1
                    elif peran == "dosen":
                        if self.kirim_teks(cid, pesan):
                            terkirim += 1

                if terkirim > 0:
                    self._set_catatan(f"Info terlambat terkirim ({jam_saja})")
            except Exception as e:
                self._set_catatan(f"Error notif terlambat: {e}")

        threading.Thread(target=tugas, daemon=True).start()

    def _format_rekap_lengkap(self, ringkasan):
        baris = [
            f"Rekap Absensi Harian ({ringkasan['tanggal']})",
            f"Total terdaftar: {ringkasan['total_siswa']}",
            f"Hadir: {ringkasan['hadir']} | Terlambat: {ringkasan['terlambat']} | Tidak hadir: {ringkasan['tidak_hadir']}",
            "",
        ]
        if ringkasan["daftar_hadir"]:
            baris.append("Tercatat hadir:")
            for item in ringkasan["daftar_hadir"]:
                jam = item["waktu"].split(" ")[1] if " " in item["waktu"] else item["waktu"]
                baris.append(
                    f"- {item['nama']} ({item['id_siswa']}): {item['status']} ({jam})"
                )
        if ringkasan["daftar_belum"]:
            baris.append("")
            baris.append("Belum/tidak hadir:")
            for item in ringkasan["daftar_belum"]:
                baris.append(f"- {item['nama']} ({item['id_siswa']})")
        return "\n".join(baris)

    def _format_rekap_wali(self, ringkasan, id_siswa):
        id_cari = id_siswa.lower()
        for item in ringkasan["daftar_hadir"]:
            if item.get("id_siswa", "").lower() == id_cari:
                jam = item["waktu"].split(" ")[1] if " " in item["waktu"] else item["waktu"]
                return (
                    f"Rekap Harian ({ringkasan['tanggal']})\n"
                    f"Nama: {item['nama']} ({item['id_siswa']})\n"
                    f"Status: {item['status']}\n"
                    f"Jam masuk: {jam} WIB"
                )
        siswa = ambil_siswa_by_id(id_siswa)
        nama = siswa["nama"] if siswa else id_siswa
        return (
            f"Rekap Harian ({ringkasan['tanggal']})\n"
            f"Nama: {nama} ({id_siswa})\n"
            "Status: Belum/tidak tercatat hadir hari ini."
        )

    def kirim_rekap_harian(self, tanggal=None):
        """Mengirim rekap harian sesuai peran penerima dan mengembalikan ringkasan hasil."""
        if not self.siap():
            return {"ok": False, "terkirim": 0, "pesan": "Token bot Telegram belum diatur di .env."}

        ringkasan = ringkasan_harian(tanggal=tanggal)
        penerima = self._daftar_penerima_aktif()
        if not penerima:
            return {"ok": False, "terkirim": 0, "pesan": "Belum ada penerima Telegram terdaftar."}

        teks_lengkap = self._format_rekap_lengkap(ringkasan)
        teks_grup = (
            f"Statistik Absensi ({ringkasan['tanggal']}): "
            f"{ringkasan['hadir']} hadir, "
            f"{ringkasan['terlambat']} terlambat, "
            f"{ringkasan['tidak_hadir']} tidak hadir."
        )

        terkirim = 0
        for p in penerima:
            peran = p["peran"]
            cid = p["chat_id"]
            if peran in ("admin", "dosen"):
                if self.kirim_teks(cid, teks_lengkap):
                    terkirim += 1
            elif peran == "wali" and p.get("id_siswa"):
                teks_anak = self._format_rekap_wali(ringkasan, p["id_siswa"])
                if self.kirim_teks(cid, teks_anak):
                    terkirim += 1
            elif peran == "grup":
                if self.kirim_teks(cid, teks_grup):
                    terkirim += 1

        self._set_catatan(f"Rekap terkirim ke {terkirim} penerima")
        return {
            "ok": terkirim > 0,
            "terkirim": terkirim,
            "ringkasan": ringkasan,
            "pesan": f"Rekap harian dikirim ke {terkirim} penerima.",
        }

    def kirim_tes(self, chat_id=None):
        """Mengirim pesan uji ke chat_id tertentu atau penerima admin aktif."""
        if not self.siap():
            return {"ok": False, "pesan": "Token bot Telegram belum diatur di .env."}

        target = str(chat_id or "").strip()
        if not target:
            target = self.ambil_admin_env()
        if not target:
            admins = [p for p in self._daftar_penerima_aktif() if p["peran"] == "admin"]
            if admins:
                target = admins[0]["chat_id"]
        if not target:
            return {"ok": False, "pesan": "Belum ada Chat ID tujuan (isi Admin di .env atau daftar penerima)."}

        waktu = time.strftime("%H:%M:%S")
        ok = self.kirim_teks(
            target,
            f"Tes koneksi berhasil! Bot Smart Lock PPVR aktif ({waktu} WIB).",
        )
        if ok:
            self._set_catatan(f"Tes kirim sukses ke {target}")
            return {"ok": True, "pesan": f"Pesan tes berhasil dikirim ke Chat ID {target}."}
        return {"ok": False, "pesan": f"Gagal mengirim pesan tes ke Chat ID {target}."}


telegram_layanan = LayananTelegram()
