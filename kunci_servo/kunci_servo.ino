// Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
// Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
// Lisensi MIT, lihat berkas LICENSE
// Penanda karya: smart-lock-ppvr-angga-2026

#include <Servo.h>

/*
 * Smart Lock Liveness — Arduino Servo + 3 LED Indikator
 * Rangkaian pin:
 *   - Pin D9 : Kabel sinyal Servo (tetap seperti sebelumnya)
 *   - Pin D5 : Resistor 220-330 ohm -> Kaki panjang (+) LED Hijau  -> GND (Palang Terbuka)
 *   - Pin D6 : Resistor 220-330 ohm -> Kaki panjang (+) LED Kuning -> GND (Proses / Kedip / Terlambat)
 *   - Pin D7 : Resistor 220-330 ohm -> Kaki panjang (+) LED Merah  -> GND (Ditolak / Alarm Bahaya / Standby)
 *
 * Perintah Serial (9600 baud, diakhiri newline \n):
 *   OPEN  -> Servo buka 90 derajat (5 detik) + LED Hijau menyala penuh
 *   WAIT  -> LED Kuning berkedip sedang 350 ms (wajah terdeteksi / tunggu kedip)
 *   LATE  -> LED Kuning & Merah berkedip bergantian 300 ms (terlambat, tunggu ACC admin)
 *   DENY  -> LED Merah berkedip sedang 260 ms (liveness gagal / presensi tutup / terkunci)
 *   ALARM -> LED Merah berkedip SANGAT CEPAT 100 ms (bahaya: orang tidak dikenal / spoof video)
 *   IDLE  -> LED Merah menyala diam (standby pintu terkunci, menunggu wajah)
 */

Servo kunci;
const int PIN_SERVO = 9;
const int PIN_LED_HIJAU = 5;
const int PIN_LED_KUNING = 6;
const int PIN_LED_MERAH = 7;

const int SUDUT_TERKUNCI = 0;
const int SUDUT_TERBUKA = 90;
const unsigned long LAMA_TERBUKA = 5000;   // milidetik
const unsigned long DEBOUNCE_MS = 1000;    // jeda minimum antar perintah OPEN
const unsigned long KEDIP_WAIT_MS = 350;
const unsigned long KEDIP_LATE_MS = 300;
const unsigned long KEDIP_DENY_MS = 260;
const unsigned long KEDIP_ALARM_MS = 100;

enum ModeLed {
  MODE_IDLE,
  MODE_WAIT,
  MODE_LATE,
  MODE_OPEN,
  MODE_DENY,
  MODE_ALARM
};

bool sedangTerbuka = false;
unsigned long waktuBukaMulai = 0;
unsigned long waktuPerintahTerakhir = 0;
unsigned long waktuKedipTerakhir = 0;
bool statusKedip = false;
ModeLed modeLed = MODE_IDLE;

void aturLed(bool hijau, bool kuning, bool merah) {
  digitalWrite(PIN_LED_HIJAU, hijau ? HIGH : LOW);
  digitalWrite(PIN_LED_KUNING, kuning ? HIGH : LOW);
  digitalWrite(PIN_LED_MERAH, merah ? HIGH : LOW);
}

void terapkanModeLed(ModeLed modeBaru) {
  modeLed = modeBaru;
  statusKedip = true;
  waktuKedipTerakhir = millis();
  if (modeLed == MODE_OPEN) {
    aturLed(true, false, false);
  } else if (modeLed == MODE_WAIT) {
    aturLed(false, true, false);
  } else if (modeLed == MODE_LATE) {
    // Mulai dengan Kuning menyala, lalu bergantian dengan Merah
    aturLed(false, true, false);
  } else if (modeLed == MODE_DENY || modeLed == MODE_ALARM) {
    aturLed(false, false, true);
  } else {
    // MODE_IDLE: LED Merah menyala diam menandakan pintu terkunci standby
    aturLed(false, false, true);
  }
}

void perbaruiAnimasiLed(unsigned long sekarang) {
  if (modeLed == MODE_WAIT) {
    if (sekarang - waktuKedipTerakhir >= KEDIP_WAIT_MS) {
      waktuKedipTerakhir = sekarang;
      statusKedip = !statusKedip;
      aturLed(false, statusKedip, false);
    }
  } else if (modeLed == MODE_LATE) {
    if (sekarang - waktuKedipTerakhir >= KEDIP_LATE_MS) {
      waktuKedipTerakhir = sekarang;
      statusKedip = !statusKedip;
      aturLed(false, statusKedip, !statusKedip);
    }
  } else if (modeLed == MODE_DENY) {
    if (sekarang - waktuKedipTerakhir >= KEDIP_DENY_MS) {
      waktuKedipTerakhir = sekarang;
      statusKedip = !statusKedip;
      aturLed(false, false, statusKedip);
    }
  } else if (modeLed == MODE_ALARM) {
    if (sekarang - waktuKedipTerakhir >= KEDIP_ALARM_MS) {
      waktuKedipTerakhir = sekarang;
      statusKedip = !statusKedip;
      aturLed(false, false, statusKedip);
    }
  }
}

void setup() {
  Serial.begin(9600);
  pinMode(PIN_LED_HIJAU, OUTPUT);
  pinMode(PIN_LED_KUNING, OUTPUT);
  pinMode(PIN_LED_MERAH, OUTPUT);

  kunci.attach(PIN_SERVO);
  kunci.write(SUDUT_TERKUNCI);
  terapkanModeLed(MODE_IDLE);
}

void loop() {
  unsigned long sekarang = millis();

  if (sedangTerbuka && (sekarang - waktuBukaMulai >= LAMA_TERBUKA)) {
    kunci.write(SUDUT_TERKUNCI);
    sedangTerbuka = false;
    terapkanModeLed(MODE_IDLE);
    Serial.println("TERKUNCI");
  }

  perbaruiAnimasiLed(sekarang);

  if (Serial.available() > 0) {
    String perintah = Serial.readStringUntil('\n');
    perintah.trim();
    if (perintah == "OPEN") {
      if (sekarang - waktuPerintahTerakhir >= DEBOUNCE_MS) {
        waktuPerintahTerakhir = sekarang;
        kunci.write(SUDUT_TERBUKA);
        sedangTerbuka = true;
        waktuBukaMulai = sekarang;
        terapkanModeLed(MODE_OPEN);
        Serial.println("OK");
        Serial.println("TERBUKA");
      } else {
        Serial.println("DEBOUNCE");
      }
    } else if (perintah == "WAIT" && !sedangTerbuka) {
      terapkanModeLed(MODE_WAIT);
    } else if (perintah == "LATE" && !sedangTerbuka) {
      terapkanModeLed(MODE_LATE);
    } else if (perintah == "DENY" && !sedangTerbuka) {
      terapkanModeLed(MODE_DENY);
    } else if (perintah == "ALARM" && !sedangTerbuka) {
      terapkanModeLed(MODE_ALARM);
    } else if (perintah == "IDLE" && !sedangTerbuka) {
      terapkanModeLed(MODE_IDLE);
    }
  }
}
