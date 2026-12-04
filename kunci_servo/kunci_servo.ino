// Smart Lock PPVR | Absensi dan Kunci Ruangan Anti Foto
// Copyright (c) 2026 Angga Pramudika, Universitas Negeri Yogyakarta
// Lisensi MIT, lihat berkas LICENSE
// Penanda karya: smart-lock-ppvr-angga-2026

#include <Servo.h>

Servo kunci;
const int PIN_SERVO = 9;
const int SUDUT_TERKUNCI = 0;
const int SUDUT_TERBUKA = 90;
const unsigned long LAMA_TERBUKA = 5000;   // milidetik
const unsigned long DEBOUNCE_MS = 1000;    // jeda minimum antar perintah OPEN

bool sedangTerbuka = false;
unsigned long waktuBukaMulai = 0;
unsigned long waktuPerintahTerakhir = 0;

void setup() {
 Serial.begin(9600);
 kunci.attach(PIN_SERVO);
 kunci.write(SUDUT_TERKUNCI);
}

void loop() {
 unsigned long sekarang = millis();

 if (sedangTerbuka && (sekarang - waktuBukaMulai >= LAMA_TERBUKA)) {
   kunci.write(SUDUT_TERKUNCI);
   sedangTerbuka = false;
   Serial.println("TERKUNCI");
 }

 if (Serial.available() > 0) {
   String perintah = Serial.readStringUntil('\n');
   perintah.trim();
   if (perintah == "OPEN") {
     if (sekarang - waktuPerintahTerakhir >= DEBOUNCE_MS) {
       waktuPerintahTerakhir = sekarang;
       kunci.write(SUDUT_TERBUKA);
       sedangTerbuka = true;
       waktuBukaMulai = sekarang;
       Serial.println("OK");
       Serial.println("TERBUKA");
     } else {
       Serial.println("DEBOUNCE");
     }
   }
 }
}
