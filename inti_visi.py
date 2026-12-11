# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

import os
import pickle
import re
import time
import cv2
import numpy as np

# ---- Pengaturan Terpusat (sesuaikan dengan hasil kalibrasi) ----
PORT_SERIAL = "COM7"          # ubah sesuai Device Manager (COM3, COM4, ...)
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

# ---- Pengaturan YuNet + SFace ----
BERKAS_MODEL_YUNET = "face_detection_yunet.onnx"
BERKAS_MODEL_SFACE = "face_recognition_sface.onnx"
BERKAS_DB_WAJAH = "wajah_sface.pkl"
AMBANG_SKOR_YUNET = 0.75
AMBANG_COSINE_SFACE = 0.42
AMBANG_COSINE_SFACE_KEDIP = 0.363
MARGIN_COSINE_SFACE = 0.08
JEDA_REKAM_FOTO = 0.15

# ---- Pengaturan Anti-Spoofing Passive (MiniFASNetV2 ONNX) ----
BERKAS_MODEL_ANTISPOOF = "antispoof_minifasnet.onnx"
SKALA_CROP_ANTISPOOF = 2.7
UKURAN_INPUT_ANTISPOOF = (80, 80)
AMBANG_ANTISPOOF_DEFAULT = 0.50

# ---- Pengaturan Kamera (terapkan saat cv2.VideoCapture dibuka di loop_visi) ----
INDEKS_KAMERA = 0            # 0 atau 1
LEBAR_KAMERA = 1280           # 640 atau 1280
TINGGI_KAMERA = 720          # 480 atau 720
KECERAHAN_KAMERA = 100        # 0 sampai 100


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


def sesuaikan_cahaya_otomatis(frame_bgr):
    """Menyesuaikan gamma secara adaptif saat ruangan terlalu gelap atau terlalu terang."""
    abu = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    rata_luma = float(np.mean(abu))
    if 85.0 <= rata_luma <= 200.0:
        return frame_bgr
    gamma = float(
        np.clip(
            np.log(115.0 / 255.0) / np.log(max(rata_luma, 10.0) / 255.0),
            0.45,
            1.8,
        )
    )
    tabel = np.array(
        [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(frame_bgr, tabel)


def ambil_detektor_yunet(
    lebar=LEBAR_KAMERA, tinggi=TINGGI_KAMERA, ambang_skor=AMBANG_SKOR_YUNET
):
    """Membuat detektor wajah YuNet dari berkas ONNX."""
    if not os.path.exists(BERKAS_MODEL_YUNET):
        raise FileNotFoundError(
            f"Model YuNet tidak ditemukan: {BERKAS_MODEL_YUNET}"
        )
    return cv2.FaceDetectorYN.create(
        BERKAS_MODEL_YUNET,
        "",
        (int(lebar), int(tinggi)),
        float(ambang_skor),
        0.3,
        100,
    )


def ambil_pengenal_sface():
    """Membuat pengenal wajah SFace dari berkas ONNX."""
    if not os.path.exists(BERKAS_MODEL_SFACE):
        raise FileNotFoundError(
            f"Model SFace tidak ditemukan: {BERKAS_MODEL_SFACE}"
        )
    return cv2.FaceRecognizerSF.create(BERKAS_MODEL_SFACE, "")


def ambil_model_antispoof(berkas_model=BERKAS_MODEL_ANTISPOOF):
    """Memuat model MiniFASNetV2 ONNX memakai OpenCV DNN (mengembalikan None jika berkas belum ada)."""
    kandidat_path = berkas_model
    if not os.path.exists(kandidat_path):
        kandidat_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), berkas_model
        )
    if not os.path.exists(kandidat_path):
        return None
    try:
        return cv2.dnn.readNetFromONNX(kandidat_path)
    except Exception as e:
        print(f"Gagal memuat model anti-spoofing ({kandidat_path}): {e}")
        return None


def potong_wajah_antispoof(
    frame_bgr,
    kotak_wajah,
    skala=SKALA_CROP_ANTISPOOF,
    ukuran=UKURAN_INPUT_ANTISPOOF,
):
    """Memotong area wajah + konteks sekitar (skala 2.7x) sesuai input MiniFASNetV2."""
    src_h, src_w = frame_bgr.shape[:2]
    x, y, box_w, box_h = kotak_wajah
    box_w = max(1, int(box_w))
    box_h = max(1, int(box_h))

    skala_efektif = min((src_h - 1) / box_h, (src_w - 1) / box_w, float(skala))
    new_w = box_w * skala_efektif
    new_h = box_h * skala_efektif
    center_x = x + box_w / 2.0
    center_y = y + box_h / 2.0

    x1 = max(0, int(center_x - new_w / 2.0))
    y1 = max(0, int(center_y - new_h / 2.0))
    x2 = min(src_w - 1, int(center_x + new_w / 2.0))
    y2 = min(src_h - 1, int(center_y + new_h / 2.0))

    potongan = frame_bgr[y1:y2 + 1, x1:x2 + 1]
    if potongan.size == 0:
        return None
    return cv2.resize(potongan, (int(ukuran[0]), int(ukuran[1])))


def cek_keaslian_wajah_antispoof(
    net_antispoof, frame_bgr, kotak_wajah, ambang=AMBANG_ANTISPOOF_DEFAULT
):
    """
    Mengecek apakah wajah berasal dari orang asli (kelas 1) atau layar/video/foto (kelas 0/2).
    Input BGR mentah rentang 0..255 (float32) NCHW 1x3x80x80 sesuai bobot resmi MiniFASNetV2.
    Mengembalikan tuple: (is_asli, skor_asli, kelas_tertinggi)
    """
    if net_antispoof is None:
        return True, 1.0, 1

    potongan = potong_wajah_antispoof(frame_bgr, kotak_wajah)
    if potongan is None:
        return False, 0.0, 0

    tensor = potongan.astype(np.float32)
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    net_antispoof.setInput(tensor)
    logits = np.asarray(net_antispoof.forward(), dtype=np.float32).reshape(1, -1)
    eks = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = eks / np.sum(eks, axis=1, keepdims=True)
    kelas = int(np.argmax(probs[0]))
    skor_asli = float(probs[0, 1]) if probs.shape[1] > 1 else float(probs[0, 0])
    is_asli = skor_asli >= float(ambang)
    return is_asli, skor_asli, kelas


def deteksi_wajah_yunet(detektor, frame_bgr):
    """Mendeteksi wajah pada frame BGR menggunakan YuNet."""
    detektor.setInputSize((frame_bgr.shape[1], frame_bgr.shape[0]))
    _, wajah = detektor.detect(frame_bgr)
    if wajah is None:
        return []
    return list(wajah)


def pilih_wajah_terbesar_yunet(wajah_list, lebar_frame, tinggi_frame):
    """Memilih satu wajah terbesar yang valid dan menjepit koordinatnya ke ukuran frame."""
    kandidat = [w for w in wajah_list if w[2] >= 40 and w[3] >= 40]
    if not kandidat:
        return None, None
    terbaik = max(kandidat, key=lambda kotak: float(kotak[2]) * float(kotak[3]))
    x1 = max(0, min(int(round(terbaik[0])), lebar_frame - 1))
    y1 = max(0, min(int(round(terbaik[1])), tinggi_frame - 1))
    x2 = max(x1 + 1, min(int(round(terbaik[0] + terbaik[2])), lebar_frame))
    y2 = max(y1 + 1, min(int(round(terbaik[1] + terbaik[3])), tinggi_frame))
    return terbaik, (x1, y1, x2 - x1, y2 - y1)


def selaraskan_wajah_sface(pengenal_sf, frame_bgr, face_row):
    """Menyelaraskan dan memotong wajah menjadi citra 112x112 siap ekstrak SFace."""
    return pengenal_sf.alignCrop(frame_bgr, face_row)


def ekstrak_fitur_sface(pengenal_sf, citra_selaras_bgr):
    """Mengekstrak vektor fitur 128-D SFace dengan salinan mandiri."""
    if citra_selaras_bgr.shape[:2] != (112, 112):
        citra_selaras_bgr = cv2.resize(citra_selaras_bgr, (112, 112))
    return pengenal_sf.feature(citra_selaras_bgr).copy()


def ekstrak_fitur_dari_berkas(citra_bgr, detektor_yunet, pengenal_sf):
    """Mengekstrak fitur SFace dari foto 112x112 selaras maupun potongan dataset lama."""
    if citra_bgr.shape[:2] == (112, 112):
        return ekstrak_fitur_sface(pengenal_sf, citra_bgr)
    berbingkai = cv2.copyMakeBorder(
        citra_bgr, 80, 80, 80, 80, cv2.BORDER_REPLICATE
    )
    wajah_list = deteksi_wajah_yunet(detektor_yunet, berbingkai)
    face_row, _ = pilih_wajah_terbesar_yunet(
        wajah_list, berbingkai.shape[1], berbingkai.shape[0]
    )
    if face_row is not None:
        wajah_selaras = selaraskan_wajah_sface(
            pengenal_sf, berbingkai, face_row
        )
    else:
        wajah_selaras = cv2.resize(citra_bgr, (112, 112))
    return ekstrak_fitur_sface(pengenal_sf, wajah_selaras)


def muat_database_wajah_sface(berkas_db_wajah=BERKAS_DB_WAJAH):
    """Memuat database embedding SFace dari berkas pickle."""
    if not os.path.exists(berkas_db_wajah):
        return {}
    with open(berkas_db_wajah, "rb") as f:
        return pickle.load(f)


def verifikasi_wajah_sface(
    pengenal_sf, fitur_wajah, database_wajah, nama_aktif=None
):
    """
    Memverifikasi identitas memakai kemiripan kosinus SFace (centroid & top-3 foto)
    serta margin terhadap orang lain jika lebih dari satu orang terdaftar.
    Mengembalikan tuple: (nama_terverifikasi_atau_None, skor_terbaik)
    """
    if not database_wajah:
        return None, 0.0

    kandidat = []
    for nama, data in database_wajah.items():
        skor_rata = float(
            pengenal_sf.match(
                fitur_wajah, data["rata_rata"], cv2.FaceRecognizerSF_FR_COSINE
            )
        )
        daftar_skor = sorted(
            (
                float(
                    pengenal_sf.match(
                        fitur_wajah, f, cv2.FaceRecognizerSF_FR_COSINE
                    )
                )
                for f in data["fitur"]
            ),
            reverse=True,
        )
        skor_top3 = (
            float(np.mean(daftar_skor[:3])) if daftar_skor else skor_rata
        )
        kandidat.append((nama, max(skor_rata, skor_top3)))

    kandidat.sort(key=lambda item: item[1], reverse=True)
    nama_terbaik, skor_terbaik = kandidat[0]
    selisih = (
        float(skor_terbaik - kandidat[1][1]) if len(kandidat) >= 2 else None
    )

    if nama_aktif == nama_terbaik:
        batas = AMBANG_COSINE_SFACE_KEDIP
        batas_margin = MARGIN_COSINE_SFACE * 0.5
    else:
        batas = AMBANG_COSINE_SFACE
        batas_margin = MARGIN_COSINE_SFACE

    if skor_terbaik >= batas and (
        selisih is None or selisih >= batas_margin
    ):
        return nama_terbaik, float(skor_terbaik)
    return None, float(skor_terbaik)


def nomor_foto_berikutnya(folder):
    """Mengembalikan nomor urut foto berikutnya agar foto lama tidak tertimpa."""
    maks = 0
    if os.path.isdir(folder):
        for berkas in os.listdir(folder):
            if not berkas.endswith(".jpg"):
                continue
            cocok = re.search(r"(\d+)\.jpg$", berkas)
            if cocok:
                maks = max(maks, int(cocok.group(1)))
            else:
                maks += 1
    return maks + 1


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
