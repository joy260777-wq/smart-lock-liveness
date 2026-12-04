# Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
# Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
# Lisensi MIT, lihat berkas LICENSE
# Penanda karya: smart-lock-ppvr-angga-2026

from absensi_kunci import jalankan_loop
from daftar_wajah import daftar_wajah
from latih_model import latih_model_sface


def tampilkan_menu():
    print()
    print("Absensi dan Kunci Ruangan Anti Foto (YuNet + SFace + Liveness)")
    print("1. Daftar wajah")
    print("2. Latih model")
    print("3. Jalankan sistem")
    print("0. Keluar")


def main():
    while True:
        tampilkan_menu()
        pilihan = input("Pilih menu (0-3): ").strip()
        if pilihan == "1":
            nama = input("Nama orang yang didaftarkan: ").strip()
            if nama:
                daftar_wajah(nama)
            else:
                print("Nama tidak boleh kosong.")
        elif pilihan == "2":
            print(latih_model_sface())
        elif pilihan == "3":
            jalankan_loop()
        elif pilihan == "0":
            print("Selesai.")
            break
        else:
            print("Pilihan tidak dikenal.")


if __name__ == "__main__":
    main()
