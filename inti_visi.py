import os
import re
import time
import cv2
import numpy as np

# ---- Pengaturan Terpusat (sesuaikan dengan hasil kalibrasi) ----
PORT_SERIAL = "COM3"          # ubah sesuai Device Manager (COM3, COM4, ...)
BAUD_SERIAL = 9600
AMBANG_CONFIDENCE = 45       # jarak LBPH maksimal, semakin kecil semakin mirip
AMBANG_CONFIDENCE_TOPK = 48.0
AMBANG_CONFIDENCE_KEDIP = 52.0
AMBANG_CONFIDENCE_TANPA_TEMPLATE = 38.0
MARGIN_CONFIDENCE_LBPH = 5.0
AMBANG_KEMIRIPAN_WAJAH = 0.65
MIN_FRAME_KONFIRMASI = 3
JUMLAH_TEMPLATE_VERIFIKASI = 12
BATAS_WAKTU_LIVENESS = 5.0   # detik menunggu kedipan setelah wajah dikenali
WAKTU_TUNGGU_ULANG = 10      # detik sebelum orang yang sama bisa absen lagi
DURASI_PESAN_SUKSES = 1.5    # detik tampilan status sukses tanpa memblokir video
JUMLAH_FOTO = 30             # foto per orang saat pendaftaran
FOLDER_DATASET = "dataset"
BERKAS_MODEL = "trainer.yml"
BERKAS_LABEL = "labels.json"
BERKAS_DB = "absensi.db"

# ---- Pengaturan Kamera (terapkan saat cv2.VideoCapture dibuka di loop_visi) ----
INDEKS_KAMERA = 2            # 0 atau 1
LEBAR_KAMERA = 1280           # 640 atau 1280
TINGGI_KAMERA = 720          # 480 atau 720
KECERAHAN_KAMERA = 50        # 0 sampai 100


def ambil_pengklasifikasi_wajah():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


def ambil_pengklasifikasi_mata():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )


def buat_clahe():
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def terapkan_clahe(citra_abu, clahe):
    return clahe.apply(citra_abu)


def siapkan_potongan_wajah(abu_mentah, kotak_wajah, clahe):
    """Memotong wajah dari grayscale mentah dan membuat versi CLAHE yang konsisten dengan latihan."""
    x, y, w, h = kotak_wajah
    potongan_mentah = cv2.resize(abu_mentah[y:y + h, x:x + w], (200, 200))
    potongan_clahe = terapkan_clahe(potongan_mentah, clahe)
    return potongan_mentah, potongan_clahe


def _siapkan_cari_template(citra_200, clahe):
    """Menyiapkan citra wajah 80x80 ter-CLAHE dan sedikit dihaluskan untuk pencocokan struktur."""
    kecil = cv2.resize(citra_200, (80, 80))
    kecil_clahe = terapkan_clahe(kecil, clahe)
    return cv2.GaussianBlur(kecil_clahe, (3, 3), 0)


def muat_template_wajah(label_ke_nama, folder_dataset=FOLDER_DATASET):
    """Memuat template area tengah wajah per orang dari dataset untuk verifikasi ganda."""
    clahe = buat_clahe()
    templates = {}
    for nama in sorted(set(label_ke_nama.values())):
        folder_orang = os.path.join(folder_dataset, nama)
        if not os.path.isdir(folder_orang):
            continue
        berkas_list = sorted(
            f for f in os.listdir(folder_orang) if f.endswith(".jpg")
        )
        if not berkas_list:
            continue
        step = max(1, len(berkas_list) // JUMLAH_TEMPLATE_VERIFIKASI)
        terpilih = berkas_list[::step][:JUMLAH_TEMPLATE_VERIFIKASI]
        daftar_template = []
        for berkas in terpilih:
            citra = cv2.imread(
                os.path.join(folder_orang, berkas), cv2.IMREAD_GRAYSCALE
            )
            if citra is None:
                continue
            cari = _siapkan_cari_template(citra, clahe)
            daftar_template.append(cari[10:70, 12:68])
        if daftar_template:
            rata_rata = np.mean(
                [t.astype(np.float32) for t in daftar_template], axis=0
            ).astype(np.uint8)
            daftar_template.append(rata_rata)
            templates[nama] = daftar_template
    return templates


def hitung_kemiripan_template(potongan_mentah, daftar_template, clahe):
    """Menghitung skor korelasi struktur wajah terdalam yang toleran terhadap pergeseran kecil."""
    if not daftar_template:
        return None
    cari = _siapkan_cari_template(potongan_mentah, clahe)
    return max(
        float(cv2.matchTemplate(cari, tmpl, cv2.TM_CCOEFF_NORMED).max())
        for tmpl in daftar_template
    )


def verifikasi_wajah(
    pengenal,
    potongan_mentah,
    potongan_clahe,
    label_ke_nama,
    template_wajah,
    clahe,
    nama_aktif=None,
):
    """
    Memverifikasi identitas wajah memakai jarak LBPH terbaik, rata-rata top-K,
    margin antar label, dan kemiripan template struktur wajah.
    Mengembalikan tuple: (nama_terverifikasi_atau_None, jarak_terbaik, skor_template)
    """
    collector = cv2.face.StandardCollector_create()
    pengenal.predict_collect(potongan_clahe, collector)
    hasil = collector.getResults(True)
    if not hasil:
        return None, 999.0, 0.0

    per_label = {}
    for lbl, dist in hasil:
        per_label.setdefault(lbl, []).append(dist)

    label_terbaik, jarak_terbaik = hasil[0]
    nama = label_ke_nama.get(str(label_terbaik))
    if not nama:
        return None, float(jarak_terbaik), 0.0

    jarak_topk = float(np.mean(per_label[label_terbaik][:5]))
    selisih_label = None
    if len(per_label) >= 2:
        jarak_lain = min(
            dists[0] for lbl, dists in per_label.items() if lbl != label_terbaik
        )
        selisih_label = float(jarak_lain - jarak_terbaik)

    daftar_tmpl = (template_wajah or {}).get(nama)
    skor_template = hitung_kemiripan_template(potongan_mentah, daftar_tmpl, clahe)

    if skor_template is not None:
        if skor_template < AMBANG_KEMIRIPAN_WAJAH:
            return None, float(jarak_terbaik), float(skor_template)

        if nama_aktif == nama:
            batas_jarak = AMBANG_CONFIDENCE_KEDIP
            batas_topk = AMBANG_CONFIDENCE_KEDIP + 3.0
            batas_margin = MARGIN_CONFIDENCE_LBPH * 0.5
        else:
            batas_jarak = AMBANG_CONFIDENCE
            batas_topk = AMBANG_CONFIDENCE_TOPK
            batas_margin = MARGIN_CONFIDENCE_LBPH

        lolos_lbph = jarak_terbaik < batas_jarak and jarak_topk < batas_topk
        lolos_margin = selisih_label is None or selisih_label >= batas_margin
        if lolos_lbph and lolos_margin:
            return nama, float(jarak_terbaik), float(skor_template)
        return None, float(jarak_terbaik), float(skor_template)

    lolos_tanpa_tmpl = (
        jarak_terbaik < AMBANG_CONFIDENCE_TANPA_TEMPLATE
        and jarak_topk < AMBANG_CONFIDENCE_TANPA_TEMPLATE + 3.0
        and (selisih_label is None or selisih_label >= MARGIN_CONFIDENCE_LBPH)
    )
    if lolos_tanpa_tmpl:
        return nama, float(jarak_terbaik), 0.0
    return None, float(jarak_terbaik), 0.0


def simpan_setingan_kamera_ke_berkas(
    indeks, lebar, tinggi, kecerahan, path_berkas=None
):
    """Memvalidasi dan menyimpan setingan kamera ke inti_visi.py secara permanen."""
    indeks = int(indeks)
    lebar = int(lebar)
    tinggi = int(tinggi)
    if indeks not in (0, 1, 2):
        raise ValueError("Indeks kamera harus 0, 1, atau 2.")
    if (lebar, tinggi) not in ((640, 480), (1280, 720)):
        raise ValueError("Resolusi kamera harus 640x480 atau 1280x720.")
    kecerahan = max(0, min(100, int(kecerahan)))

    target_path = path_berkas or os.path.abspath(__file__)
    with open(target_path, "r", encoding="utf-8") as f:
        isi = f.read()

    pengganti = [
        (r"^INDEKS_KAMERA\s*=\s*\d+", f"INDEKS_KAMERA = {indeks}"),
        (r"^LEBAR_KAMERA\s*=\s*\d+", f"LEBAR_KAMERA = {lebar}"),
        (r"^TINGGI_KAMERA\s*=\s*\d+", f"TINGGI_KAMERA = {tinggi}"),
        (r"^KECERAHAN_KAMERA\s*=\s*\d+", f"KECERAHAN_KAMERA = {kecerahan}"),
    ]
    for pola, nilai_baru in pengganti:
        isi = re.sub(pola, nilai_baru, isi, count=1, flags=re.MULTILINE)

    with open(target_path, "w", encoding="utf-8") as f:
        f.write(isi)

    if path_berkas is None:
        global INDEKS_KAMERA, LEBAR_KAMERA, TINGGI_KAMERA, KECERAHAN_KAMERA
        INDEKS_KAMERA = indeks
        LEBAR_KAMERA = lebar
        TINGGI_KAMERA = tinggi
        KECERAHAN_KAMERA = kecerahan

    return {
        "indeks": indeks,
        "lebar": lebar,
        "tinggi": tinggi,
        "resolusi": f"{lebar}x{tinggi}",
        "kecerahan": kecerahan,
    }


class PelacakLiveness:
    """Melacak kedipan mata secara non-blocking untuk satu sesi wajah."""

    def __init__(self, batas_waktu=BATAS_WAKTU_LIVENESS, durasi_sukses=DURASI_PESAN_SUKSES):
        self.batas_waktu = batas_waktu
        self.durasi_sukses = durasi_sukses
        self.nama_aktif = None
        self.waktu_mulai = 0.0
        self.mata_hilang = 0
        self.mata_terlihat = False
        self.kedipan = 0
        self.gagal_liveness = False
        self.tampil_sukses_hingga = 0.0
        self.nama_sukses = ""

    def reset(self, hapus_sukses=False):
        self.nama_aktif = None
        self.waktu_mulai = 0.0
        self.mata_hilang = 0
        self.mata_terlihat = False
        self.kedipan = 0
        self.gagal_liveness = False
        if hapus_sukses:
            self.tampil_sukses_hingga = 0.0
            self.nama_sukses = ""

    def mulai_sesi(self, nama):
        self.nama_aktif = nama
        self.waktu_mulai = time.time()
        self.mata_hilang = 0
        self.mata_terlihat = False
        self.kedipan = 0
        self.gagal_liveness = False

    def sedang_tampil_sukses(self, sekarang=None):
        if sekarang is None:
            sekarang = time.time()
        return sekarang < self.tampil_sukses_hingga

    def tandai_sukses(self, nama, sekarang=None):
        if sekarang is None:
            sekarang = time.time()
        self.nama_sukses = nama
        self.tampil_sukses_hingga = sekarang + self.durasi_sukses
        self.reset()

    def perbarui(self, abu, kotak_wajah, pengklasifikasi_mata, nama):
        """
        Memperbarui status kedip untuk wajah yang dikenali.
        Mengembalikan tuple: (lolos_kedip, sisa_detik, gagal_waktu)
        """
        sekarang = time.time()
        if self.nama_aktif != nama:
            self.mulai_sesi(nama)

        x, y, w, h = kotak_wajah
        tinggi_mata = max(1, int(h * 0.5))
        roi_mata = abu[y:y + tinggi_mata, x:x + w]

        mata_list = pengklasifikasi_mata.detectMultiScale(
            roi_mata, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15)
        )

        if len(mata_list) > 0:
            if self.mata_terlihat and 1 <= self.mata_hilang <= 5:
                self.kedipan += 1
            self.mata_hilang = 0
            self.mata_terlihat = True
        else:
            if self.mata_terlihat:
                self.mata_hilang += 1

        sisa = self.batas_waktu - (sekarang - self.waktu_mulai)
        if self.kedipan >= 1:
            return True, max(0.0, sisa), False

        if sisa <= 0:
            self.gagal_liveness = True
            return False, 0.0, True

        return False, max(0.0, sisa), False
