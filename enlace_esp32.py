"""Envía las órdenes a la ESP32 por USB (serial) o WiFi (HTTP). Modo 'simulado' = sin placa.

Protocolo:  serial -> "M,<izq>,<der>\\n"   respuesta "OK,..."
            WiFi   -> GET http://<ip>/m?i=<izq>&d=<der>
Se envía cada vez que cambia la orden y además cada 0,25 s (latido). Si la ESP32
deja de recibir durante 0,8 s, se detiene sola.
"""
import ipaddress
import threading
import time
import urllib.request

# Sin proxy: la ESP32 está en la red local
_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class EnlaceESP32:
    def __init__(self, leer_estado):
        self._leer = leer_estado
        self._lock = threading.Lock()
        self.modo, self.destino, self._serial = "simulado", "", None
        self._ultimo_ok, self.error = 0.0, ""
        threading.Thread(target=self._bucle, daemon=True).start()

    def conectar(self, modo, destino=""):
        with self._lock:
            self._cerrar()
            self.error, self._ultimo_ok = "", 0.0
            if modo == "serial":
                import serial                      # paquete pyserial
                self._serial = serial.Serial(destino, 115200, timeout=0, write_timeout=0.3)
            elif modo == "wifi":
                destino = str(ipaddress.ip_address(destino.strip()))   # solo una IP válida
            elif modo != "simulado":
                raise ValueError("Modo desconocido")
            self.modo, self.destino = modo, destino

    def _cerrar(self):
        if self._serial:
            try:
                self._serial.write(b"M,0,0\n")
                self._serial.close()
            except Exception:
                pass
        self._serial, self.modo = None, "simulado"

    def _enviar(self, izq, der):
        with self._lock:
            modo, destino = self.modo, self.destino
            if modo == "serial":
                self._serial.write(f"M,{izq},{der}\n".encode())
                if b"OK" in self._serial.read(self._serial.in_waiting or 0):
                    self._ultimo_ok = time.monotonic()
                return
        if modo == "wifi":
            with _HTTP.open(f"http://{destino}/m?i={izq}&d={der}", timeout=0.5) as r:
                r.read()
            self._ultimo_ok = time.monotonic()

    def _bucle(self):
        previo, t_envio = None, 0.0
        while True:
            e = self._leer()
            orden = (e["izq"], e["der"])
            if orden != previo or time.monotonic() - t_envio >= 0.25:
                try:
                    self._enviar(*orden)
                    self.error = ""
                except Exception as ex:
                    self.error = str(ex)
                previo, t_envio = orden, time.monotonic()
            time.sleep(0.02)

    def info(self):
        return {"modo": self.modo, "destino": self.destino, "error": self.error,
                "responde": self.modo != "simulado" and time.monotonic() - self._ultimo_ok < 1.5}
