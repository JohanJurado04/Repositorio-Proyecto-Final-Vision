"""Convierte la ruta del modelo en órdenes de ruedas y las ejecuta en el tiempo.

El ejecutor es el ÚNICO reloj del sistema: la interfaz y la ESP32 leen el mismo
estado (velocidad izquierda y derecha, de -100 a 100), así se mueven sincronizados.
"""
import math
import threading
import time

# ---- Ajustes (calíbralos a tu gusto) ----------------------------------------
VEL_NORMAL = 70          # % de PWM en "avanzar"
VEL_PRECAUCION = 45      # % de PWM en "avanzar_con_precaucion"
VEL_GIRO = 55            # % de PWM al girar sobre el eje
MS_POR_CELDA = 1200      # duración de un avance de 1 celda
MS_POR_45_GRADOS = 600   # duración de un giro de 45 grados

ORDENES_MANUALES = {     # nombre: (rueda izquierda, rueda derecha)
    "ADELANTE": (VEL_NORMAL, VEL_NORMAL),
    "ATRAS": (-VEL_NORMAL, -VEL_NORMAL),
    "GIRAR_IZQUIERDA": (-VEL_GIRO, VEL_GIRO),
    "GIRAR_DERECHA": (VEL_GIRO, -VEL_GIRO),
}


def _paso(orden, izq, der, ms):
    return {"orden": orden, "izq": int(izq), "der": int(der), "ms": int(ms)}


def ruta_a_ordenes(ruta, accion, max_celdas=None):
    """ruta: lista de celdas [fila, col]; la fila 0 está arriba (lo más lejano).

    Rumbo 0 = hacia el frente de la cámara; positivo = derecha. En cada tramo el
    rover primero gira lo necesario y luego avanza. Es una aproximación en lazo
    abierto: trata la rejilla como plana e ignora la perspectiva.
    """
    if accion == "detenerse" or not ruta or len(ruta) < 2:
        return []
    vel = VEL_PRECAUCION if accion == "avanzar_con_precaucion" else VEL_NORMAL
    celdas = ruta if max_celdas is None else ruta[: max_celdas + 1]
    pasos, rumbo = [], 0
    for (f0, c0), (f1, c1) in zip(celdas, celdas[1:]):
        objetivo = round(math.degrees(math.atan2(c1 - c0, f0 - f1)))
        giro = (objetivo - rumbo + 180) % 360 - 180
        if giro:
            s = 1 if giro > 0 else -1
            pasos.append(_paso("GIRAR_DERECHA" if s > 0 else "GIRAR_IZQUIERDA",
                               s * VEL_GIRO, -s * VEL_GIRO,
                               MS_POR_45_GRADOS * abs(giro) / 45))
        rumbo = objetivo
        # a menor velocidad se tarda más en recorrer la misma celda
        ms = MS_POR_CELDA * math.hypot(f1 - f0, c1 - c0) * VEL_NORMAL / vel
        if pasos and pasos[-1]["orden"] == "ADELANTE":
            pasos[-1]["ms"] += int(ms)
        else:
            pasos.append(_paso("ADELANTE", vel, vel, ms))
    return pasos


class Ejecutor:
    def __init__(self):
        self._lock = threading.Lock()
        self._pasos, self._i, self._fin = [], -1, 0.0
        threading.Thread(target=self._bucle, daemon=True).start()

    def ejecutar(self, pasos):
        with self._lock:
            self._pasos = [dict(p) for p in pasos]
            self._i, self._fin = -1, 0.0
            self._avanzar()

    def detener(self):
        self.ejecutar([])

    def _avanzar(self):                      # llamar con el candado tomado
        self._i += 1
        if self._i < len(self._pasos):
            self._fin = time.monotonic() + self._pasos[self._i]["ms"] / 1000

    def _bucle(self):
        while True:
            with self._lock:
                if self._i < len(self._pasos) and time.monotonic() >= self._fin:
                    self._avanzar()
            time.sleep(0.02)

    def estado(self):
        with self._lock:
            if 0 <= self._i < len(self._pasos) and time.monotonic() < self._fin + 0.1:
                p = self._pasos[self._i]
                return {"orden": p["orden"], "izq": p["izq"], "der": p["der"],
                        "paso": self._i, "total": len(self._pasos), "activo": True}
            return {"orden": "ALTO", "izq": 0, "der": 0, "paso": -1,
                    "total": len(self._pasos), "activo": False}
