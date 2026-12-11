(function () {
  "use strict";

  let audioCtx = null;
  let audioSiap = false;
  let suaraAktif = false;
  let kunciStorage = "ppvr_suara_user";
  let suaraIdTerakhir = null;
  let suaraIndonesia = null;

  // Antrean suara non-memotong: kalimat aktif selesai dulu sebelum event berikutnya berbunyi
  let sedangMemutar = false;
  let waktuSelesaiTerakhir = 0;
  let antreanBerikutnya = null;
  let ucapanAktif = null;
  let timerBicara = null;
  let timerPengamanSelesai = null;
  let timerJedaAntrean = null;

  const JEDA_NAPAS_BIASA_MS = 2500;
  const JEDA_NAPAS_PENTING_MS = 450;
  const BATAS_KADALUARSA_ANTREAN_MS = 6500;

  // Pemulihan stream kamera berbasis error & frame_id (fix bug reload 4 detik)
  let frameServerTerakhir = 0;
  let waktuGagalStream = 0;
  let cekStreamTimer = null;

  function escapeHtml(teks) {
    return String(teks ?? "").replace(/[&<>"']/g, function (c) {
      return {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      }[c];
    });
  }

  function cariVoiceIndonesia() {
    if (!("speechSynthesis" in window)) return null;
    const daftar = window.speechSynthesis.getVoices() || [];
    if (!daftar.length) return null;
    const idVoices = daftar.filter((v) =>
      String(v.lang || "").toLowerCase().startsWith("id")
    );
    if (!idVoices.length) return null;
    const prioritas = idVoices.find((v) =>
      /gadis|ardi|google|natural|online/i.test(v.name || "")
    );
    return prioritas || idVoices[0];
  }

  if ("speechSynthesis" in window) {
    suaraIndonesia = cariVoiceIndonesia();
    window.speechSynthesis.onvoiceschanged = function () {
      suaraIndonesia = cariVoiceIndonesia();
    };
  }

  function siapkanAudioContext() {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      if (!audioCtx) audioCtx = new Ctx();
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      audioSiap = audioCtx.state === "running";
      return audioCtx;
    } catch (e) {
      return null;
    }
  }

  function nada(ctx, freq, mulai, durasi, tipeGelombang, volume) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = tipeGelombang || "sine";
    osc.frequency.setValueAtTime(freq, mulai);
    gain.gain.setValueAtTime(0.001, mulai);
    gain.gain.linearRampToValueAtTime(volume || 0.22, mulai + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.001, mulai + durasi);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(mulai);
    osc.stop(mulai + durasi + 0.02);
  }

  function sirineSapuan(ctx, freqAwal, freqPuncak, freqAkhir, mulai, durasi, tipe, volume) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = tipe || "sawtooth";
    const tengah = mulai + durasi * 0.5;
    osc.frequency.setValueAtTime(freqAwal, mulai);
    osc.frequency.linearRampToValueAtTime(freqPuncak, tengah);
    osc.frequency.linearRampToValueAtTime(freqAkhir, mulai + durasi);
    gain.gain.setValueAtTime(0.001, mulai);
    gain.gain.linearRampToValueAtTime(volume || 0.26, mulai + 0.02);
    gain.gain.setValueAtTime(volume || 0.26, mulai + durasi - 0.04);
    gain.gain.exponentialRampToValueAtTime(0.001, mulai + durasi);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(mulai);
    osc.stop(mulai + durasi + 0.02);
  }

  function skorPrioritas(tipe, prioritasServer) {
    if (prioritasServer === "bahaya") return 3;
    if (prioritasServer === "tinggi") return 2;
    if (prioritasServer === "normal") return 1;
    if (prioritasServer === "rendah") return 0;
    if (tipe === "belum_terdaftar" || tipe === "spoof") return 3;
    if (
      tipe === "terbuka" ||
      tipe === "izin_keluar" ||
      tipe === "terlambat" ||
      tipe === "liveness_gagal" ||
      tipe === "terkunci" ||
      tipe === "aksi_tolak" ||
      tipe === "aksi_sukses"
    ) {
      return 2;
    }
    if (tipe === "tidak_ada_wajah") return 0;
    return 1;
  }

  /**
   * Memainkan efek suara (SFX) sesuai jenis kondisi/tindakan.
   * Mengembalikan estimasi durasi ms agar narasi dimulai persis setelah SFX selesai.
   */
  function putarEfekSuara(tipe) {
    const ctx = siapkanAudioContext();
    if (!ctx) return 0;
    const t = ctx.currentTime + 0.01;

    switch (tipe) {
      case "belum_terdaftar":
        // Sirine alarm bahaya 3 siklus tegas (orang tidak dikenal / penyusup)
        sirineSapuan(ctx, 640, 1020, 640, t, 0.36, "sawtooth", 0.26);
        sirineSapuan(ctx, 320, 510, 320, t, 0.36, "triangle", 0.14);
        sirineSapuan(ctx, 640, 1020, 640, t + 0.40, 0.36, "sawtooth", 0.26);
        sirineSapuan(ctx, 320, 510, 320, t + 0.40, 0.36, "triangle", 0.14);
        sirineSapuan(ctx, 720, 1120, 520, t + 0.80, 0.40, "sawtooth", 0.28);
        return 1260;

      case "spoof":
        // Alarm bahaya klakson cepat 4 nada bergantian (video/layar HP palsu)
        nada(ctx, 940, t, 0.18, "sawtooth", 0.24);
        nada(ctx, 540, t + 0.21, 0.18, "sawtooth", 0.24);
        nada(ctx, 940, t + 0.42, 0.18, "sawtooth", 0.24);
        nada(ctx, 540, t + 0.63, 0.24, "sawtooth", 0.26);
        return 940;

      case "terlambat":
        // Chime peringatan terlambat 3 nada ("ting-tong-tong")
        nada(ctx, 640, t, 0.16, "triangle", 0.24);
        nada(ctx, 440, t + 0.19, 0.16, "triangle", 0.24);
        nada(ctx, 392, t + 0.38, 0.24, "triangle", 0.24);
        return 660;

      case "terbuka":
        // Chime sukses 3 nada naik ceria
        nada(ctx, 523.25, t, 0.11, "triangle", 0.22);
        nada(ctx, 659.25, t + 0.12, 0.11, "triangle", 0.22);
        nada(ctx, 783.99, t + 0.24, 0.22, "triangle", 0.24);
        return 490;

      case "izin_keluar":
        // Ding lembut 2 nada
        nada(ctx, 587.33, t, 0.11, "sine", 0.20);
        nada(ctx, 880.0, t + 0.12, 0.18, "sine", 0.20);
        return 350;

      case "minta_kedip":
        // Bip halus 1 nada
        nada(ctx, 660, t, 0.11, "sine", 0.17);
        return 180;

      case "tidak_ada_wajah":
        // Ping radar lembut
        nada(ctx, 440, t, 0.12, "sine", 0.14);
        nada(ctx, 523.25, t + 0.15, 0.15, "sine", 0.14);
        return 350;

      case "liveness_gagal":
        // 3 beep gagal ("tut-tut-tut")
        nada(ctx, 280, t, 0.11, "square", 0.16);
        nada(ctx, 280, t + 0.14, 0.11, "square", 0.16);
        nada(ctx, 210, t + 0.28, 0.20, "square", 0.18);
        return 520;

      case "terkunci":
      case "aksi_tolak":
        // Nada blokir rendah
        nada(ctx, 250, t, 0.14, "triangle", 0.22);
        nada(ctx, 185, t + 0.16, 0.22, "triangle", 0.22);
        return 410;

      case "aksi_sukses":
        nada(ctx, 523.25, t, 0.10, "sine", 0.18);
        nada(ctx, 659.25, t + 0.11, 0.15, "sine", 0.18);
        return 300;

      default:
        nada(ctx, 540, t, 0.10, "sine", 0.15);
        return 160;
    }
  }

  function bersihkanTimerSuara() {
    if (timerBicara) {
      clearTimeout(timerBicara);
      timerBicara = null;
    }
    if (timerPengamanSelesai) {
      clearTimeout(timerPengamanSelesai);
      timerPengamanSelesai = null;
    }
    if (timerJedaAntrean) {
      clearTimeout(timerJedaAntrean);
      timerJedaAntrean = null;
    }
  }

  function selesaikanPutarAktif() {
    if (timerPengamanSelesai) {
      clearTimeout(timerPengamanSelesai);
      timerPengamanSelesai = null;
    }
    ucapanAktif = null;
    sedangMemutar = false;
    waktuSelesaiTerakhir = Date.now();

    if (!suaraAktif || !antreanBerikutnya) return;

    const berikut = antreanBerikutnya;
    antreanBerikutnya = null;

    // Buang antrean normal jika sudah terlalu lama menunggu
    const umur = Date.now() - berikut.waktuMasuk;
    if (berikut.skorPrio < 2 && umur > BATAS_KADALUARSA_ANTREAN_MS) {
      return;
    }

    const jeda =
      berikut.skorPrio >= 2 ? JEDA_NAPAS_PENTING_MS : JEDA_NAPAS_BIASA_MS;
    timerJedaAntrean = setTimeout(function () {
      timerJedaAntrean = null;
      if (!suaraAktif || sedangMemutar) return;
      eksekusiPutarSuara(berikut.tipe, berikut.teks);
    }, jeda);
  }

  function bicaraIndonesia(teks, padaSelesai) {
    if (!teks || !("speechSynthesis" in window)) {
      if (padaSelesai) padaSelesai();
      return;
    }
    let sudahSelesai = false;
    function selesaiSekali() {
      if (sudahSelesai) return;
      sudahSelesai = true;
      if (padaSelesai) padaSelesai();
    }

    try {
      const isi = String(teks);
      const ucap = new SpeechSynthesisUtterance(isi);
      ucapanAktif = ucap;
      if (!suaraIndonesia) suaraIndonesia = cariVoiceIndonesia();
      if (suaraIndonesia) ucap.voice = suaraIndonesia;
      ucap.lang = "id-ID";
      ucap.rate = 1.0;
      ucap.pitch = 1.0;
      ucap.volume = 1.0;
      ucap.onend = selesaiSekali;
      ucap.onerror = selesaiSekali;

      // Timer pengaman jika browser tidak memicu event onend (tab background/Chromium quirk)
      const estimasiMs = Math.max(3500, Math.min(13000, isi.length * 95 + 2200));
      timerPengamanSelesai = setTimeout(selesaiSekali, estimasiMs);

      window.speechSynthesis.speak(ucap);
    } catch (e) {
      selesaiSekali();
    }
  }

  function eksekusiPutarSuara(tipe, teks) {
    if (!suaraAktif) return;
    sedangMemutar = true;
    const jedaMs = putarEfekSuara(tipe);
    timerBicara = setTimeout(function () {
      timerBicara = null;
      if (!suaraAktif) {
        sedangMemutar = false;
        return;
      }
      bicaraIndonesia(teks, selesaikanPutarAktif);
    }, jedaMs);
  }

  function mainkanEventSuara(tipe, teks, prioritasServer, paksa) {
    if (!suaraAktif || !teks) return;
    const skorPrio = skorPrioritas(tipe, prioritasServer);

    if (paksa) {
      bersihkanTimerSuara();
      antreanBerikutnya = null;
      if ("speechSynthesis" in window) {
        try {
          window.speechSynthesis.cancel();
        } catch (e) {}
      }
      sedangMemutar = false;
      eksekusiPutarSuara(tipe, teks);
      return;
    }

    // Jika sedang memutar SFX/narasi, JANGAN potong kalimat yang sedang dibacakan!
    const masihBerbicara =
      sedangMemutar ||
      ("speechSynthesis" in window && window.speechSynthesis.speaking);
    if (masihBerbicara) {
      // Abaikan event ringan (misal tidak_ada_wajah) saat sedang berbicara
      if (skorPrio <= 0) return;
      // Simpan di 1 slot antrean terbaru jika prioritasnya sama atau lebih tinggi
      if (!antreanBerikutnya || skorPrio >= antreanBerikutnya.skorPrio) {
        antreanBerikutnya = {
          tipe,
          teks,
          skorPrio,
          waktuMasuk: Date.now(),
        };
      }
      return;
    }

    // Cek jeda napas setelah kalimat sebelumnya selesai
    const selisihSelesai = Date.now() - waktuSelesaiTerakhir;
    if (skorPrio <= 1 && selisihSelesai < JEDA_NAPAS_BIASA_MS) {
      return;
    }

    if (skorPrio >= 2 && selisihSelesai < JEDA_NAPAS_PENTING_MS) {
      if (timerJedaAntrean) clearTimeout(timerJedaAntrean);
      const sisaJeda = JEDA_NAPAS_PENTING_MS - selisihSelesai;
      timerJedaAntrean = setTimeout(function () {
        timerJedaAntrean = null;
        if (!suaraAktif || sedangMemutar) return;
        eksekusiPutarSuara(tipe, teks);
      }, sisaJeda);
      return;
    }

    if (timerJedaAntrean) {
      clearTimeout(timerJedaAntrean);
      timerJedaAntrean = null;
    }
    eksekusiPutarSuara(tipe, teks);
  }

  function perbaruiTampilanTombolSuara() {
    const btn = document.getElementById("btn-toggle-suara");
    const banner = document.getElementById("banner-suara");
    if (btn) {
      btn.textContent = suaraAktif ? "Suara: ON" : "Suara: OFF";
      btn.className = suaraAktif
        ? "nav-link btn-nav-hijau"
        : "nav-link btn-nav-merah";
    }
    if (banner) {
      if (suaraAktif && !audioSiap) {
        banner.classList.remove("tersembunyi");
      } else {
        banner.classList.add("tersembunyi");
      }
    }
  }

  function bukaKunciAudio(denganKonfirmasi) {
    const ctx = siapkanAudioContext();
    audioSiap = true;
    if (ctx && ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }
    if (!suaraAktif) {
      suaraAktif = true;
      localStorage.setItem(kunciStorage, "1");
    }
    perbaruiTampilanTombolSuara();
    if (denganKonfirmasi) {
      mainkanEventSuara("aksi_sukses", "Sistem suara aktif.", "tinggi", true);
    }
  }

  function tesAlarmBahaya() {
    bukaKunciAudio(false);
    mainkanEventSuara(
      "belum_terdaftar",
      "Peringatan bahaya! Wajah tidak dikenal dan belum terdaftar. Silakan hubungi admin.",
      "bahaya",
      true
    );
  }

  function inisialisasiSuara(modeHalaman) {
    kunciStorage =
      modeHalaman === "admin" ? "ppvr_suara_admin" : "ppvr_suara_user";
    const tersimpan = localStorage.getItem(kunciStorage);
    if (tersimpan === null) {
      // Layar User (laptop) default ON; Admin default OFF agar tidak dobel suara
      suaraAktif = modeHalaman !== "admin";
    } else {
      suaraAktif = tersimpan === "1";
    }
    perbaruiTampilanTombolSuara();

    const btn = document.getElementById("btn-toggle-suara");
    if (btn) {
      btn.addEventListener("click", function () {
        if (!suaraAktif) {
          bukaKunciAudio(true);
        } else {
          suaraAktif = false;
          localStorage.setItem(kunciStorage, "0");
          bersihkanTimerSuara();
          antreanBerikutnya = null;
          sedangMemutar = false;
          if ("speechSynthesis" in window) window.speechSynthesis.cancel();
          perbaruiTampilanTombolSuara();
        }
      });
    }

    const btnBanner = document.getElementById("btn-aktifkan-suara");
    if (btnBanner) {
      btnBanner.addEventListener("click", function () {
        bukaKunciAudio(true);
      });
    }

    function unlockSekali() {
      if (suaraAktif && !audioSiap) {
        siapkanAudioContext();
        audioSiap = true;
        perbaruiTampilanTombolSuara();
      }
      document.removeEventListener("pointerdown", unlockSekali);
    }
    document.addEventListener("pointerdown", unlockSekali);
  }

  function tandaiSuaraSudahDiputar(idBaru) {
    const id = Number(idBaru || 0);
    if (id > Number(suaraIdTerakhir || 0)) {
      suaraIdTerakhir = id;
    }
  }

  function prosesEventSuaraDariStatus(d) {
    const idBaru = Number(d.suara_id || 0);
    if (suaraIdTerakhir === null) {
      suaraIdTerakhir = idBaru;
      return;
    }
    if (idBaru > suaraIdTerakhir) {
      suaraIdTerakhir = idBaru;
      if (d.suara_teks) {
        mainkanEventSuara(
          d.suara_tipe || "aksi_info",
          d.suara_teks,
          d.suara_prioritas || ""
        );
      }
    }
  }

  function renderLedVirtual(ledState) {
    const s = String(ledState || "IDLE").toUpperCase();
    const dotH = document.getElementById("led-hijau");
    const dotK = document.getElementById("led-kuning");
    const dotM = document.getElementById("led-merah");
    const lbl = document.getElementById("led-label");
    const panel = dotH ? dotH.closest(".led-panel") : null;
    if (!dotH || !dotK || !dotM) return;

    dotH.className = "led-dot" + (s === "OPEN" ? " hijau-aktif" : "");
    dotK.className =
      "led-dot" +
      (s === "WAIT"
        ? " kuning-aktif"
        : s === "LATE"
          ? " kuning-terlambat"
          : "");
    dotM.className =
      "led-dot" +
      (s === "ALARM"
        ? " merah-alarm"
        : s === "DENY"
          ? " merah-aktif"
          : s === "LATE"
            ? " merah-terlambat"
            : s === "IDLE"
              ? " merah-diam"
              : "");

    if (panel) {
      panel.classList.toggle("led-panel-alarm", s === "ALARM");
      panel.classList.toggle("led-panel-late", s === "LATE");
    }

    if (lbl) {
      const peta = {
        OPEN: "LED: HIJAU (TERBUKA)",
        WAIT: "LED: KUNING (PROSES)",
        LATE: "LED: KUNING+MERAH (TERLAMBAT)",
        DENY: "LED: MERAH (DITOLAK)",
        ALARM: "LED: MERAH CEPAT (BAHAYA!)",
        IDLE: "LED: STANDBY",
      };
      lbl.textContent = peta[s] || "LED: STANDBY";
    }
  }

  function muatUlangStreamKamera() {
    const img = document.getElementById("kamera-stream");
    if (!img) return;
    waktuGagalStream = 0;
    img.src = "/video_feed?t=" + Date.now();
  }

  function catatFrameServer(frameId) {
    frameServerTerakhir = Number(frameId || 0);
  }

  function pasangPemulihanStreamKamera() {
    const img = document.getElementById("kamera-stream");
    if (!img) return;
    img.addEventListener("error", function () {
      setTimeout(muatUlangStreamKamera, 1200);
    });
    if (cekStreamTimer) clearInterval(cekStreamTimer);
    cekStreamTimer = setInterval(function () {
      if (frameServerTerakhir > 0 && img.naturalWidth === 0) {
        if (!waktuGagalStream) {
          waktuGagalStream = Date.now();
        } else if (Date.now() - waktuGagalStream > 3500) {
          muatUlangStreamKamera();
        }
      } else {
        waktuGagalStream = 0;
      }
    }, 1500);
  }

  function aturPesanKotak(idElemen, teks, teksKosong) {
    const el = document.getElementById(idElemen);
    if (!el) return;
    const t = String(teks || "").trim();
    if (t) {
      el.textContent = t;
      el.classList.remove("kosong");
    } else {
      el.textContent = teksKosong || "Siap menerima perintah.";
      el.classList.add("kosong");
    }
  }

  window.PPVR = {
    escapeHtml,
    inisialisasiSuara,
    prosesEventSuaraDariStatus,
    mainkanEventSuara,
    tesAlarmBahaya,
    tandaiSuaraSudahDiputar,
    renderLedVirtual,
    muatUlangStreamKamera,
    catatFrameServer,
    pasangPemulihanStreamKamera,
    aturPesanKotak,
  };
})();
