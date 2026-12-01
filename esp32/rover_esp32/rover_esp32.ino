// Emulador del rover en ESP32. Recibe velocidades de -100 a 100 por USB o WiFi.
#include <WiFi.h>
#include <WebServer.h>

// ---- WiFi: déjalo en "" para usar solo USB ----
const char* WIFI_SSID  = "";
const char* WIFI_CLAVE = "";

// ---- Pines: LED + resistencia 220 ohm a GND, o IN1..IN4 de un L298N ----
const int IZQ_ADE = 25, IZQ_ATR = 26;
const int DER_ADE = 32, DER_ATR = 33;
const int LED_ALTO = 27;

const unsigned long TIEMPO_SEGURIDAD = 800;  // ms sin órdenes -> detener

WebServer servidor(80);
unsigned long ultimaOrden = 0;
bool usaWifi = false;
char linea[32];
int largo = 0;

void lado(int pinAde, int pinAtr, int v) {
  v = constrain(v, -100, 100);
  analogWrite(pinAde, v > 0 ? map(v, 0, 100, 0, 255) : 0);
  analogWrite(pinAtr, v < 0 ? map(-v, 0, 100, 0, 255) : 0);
}

void mover(int izq, int der) {
  lado(IZQ_ADE, IZQ_ATR, izq);
  lado(DER_ADE, DER_ATR, der);
  digitalWrite(LED_ALTO, izq == 0 && der == 0);
}

void atenderHTTP() {
  if (!servidor.hasArg("i") || !servidor.hasArg("d")) {
    servidor.send(400, "text/plain", "faltan i, d");
    return;
  }
  ultimaOrden = millis();
  mover(servidor.arg("i").toInt(), servidor.arg("d").toInt());
  servidor.send(200, "text/plain", "OK");
}

void setup() {
  Serial.begin(115200);
  const int pines[] = {IZQ_ADE, IZQ_ATR, DER_ADE, DER_ATR, LED_ALTO};
  for (int p : pines) pinMode(p, OUTPUT);
  mover(0, 0);
  if (strlen(WIFI_SSID) > 0) {
    WiFi.begin(WIFI_SSID, WIFI_CLAVE);
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) delay(300);
    if (WiFi.status() == WL_CONNECTED) {
      usaWifi = true;
      servidor.on("/m", atenderHTTP);
      servidor.begin();
      Serial.print("IP: ");
      Serial.println(WiFi.localIP());
    } else {
      Serial.println("Sin WiFi; queda disponible USB");
    }
  }
}

void loop() {
  if (usaWifi) servidor.handleClient();
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      linea[largo] = '\0';
      int izq, der;
      if (sscanf(linea, "M,%d,%d", &izq, &der) == 2) {
        ultimaOrden = millis();
        mover(izq, der);
        Serial.printf("OK,%d,%d\n", izq, der);
      }
      largo = 0;
    } else if (largo < (int)sizeof(linea) - 1) {
      linea[largo++] = c;
    }
  }
  if (millis() - ultimaOrden > TIEMPO_SEGURIDAD) mover(0, 0);
}
