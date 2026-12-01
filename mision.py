"""Modo continuo: obtener un lote -> analizar cada imagen -> ejecutar la orden -> repetir."""
import atexit
import collections
import glob
import os
import subprocess
import sys
import threading
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
PAUSA_ALTO = 2.0          # segundos detenido cuando el modelo dice "detenerse"
PAUSA_ENTRE = 0.8         # segundos entre una imagen y la siguiente
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class Mision:
    def __init__(self, ejecutor, analizar_archivo):
        self.ejecutor, self.analizar = ejecutor, analizar_archivo
        self._lock = threading.RLock()
        self._parar = threading.Event()
        self._parar.set()
        self._hilo, self._proceso = None, None
        self.resultado, self._n_resultado = None, 0
        self._datos = {"fase": "apagado", "mensaje": "", "lote": 0, "resumen": {}}
        atexit.register(self._matar_generador)

    def info(self):
        with self._lock:
            return dict(self._datos, resumen=dict(self._datos["resumen"]),
                        activa=not self._parar.is_set(), resultado_id=self._n_resultado)

    def _poner(self, parar, **datos):
        with self._lock:
            if not parar.is_set():
                self._datos.update(datos)

    def iniciar(self, fuente="generador", n=20, carpeta="", repetir=True):
        with self._lock:
            if self._hilo and self._hilo.is_alive():
                raise RuntimeError("El modo continuo ya está en marcha o terminando de detenerse.")
            self._parar = threading.Event()
            self._datos = {"fase": "iniciando", "mensaje": "Iniciando...", "lote": 0, "resumen": {}}
            self._hilo = threading.Thread(target=self._correr, daemon=True,
                                          args=(self._parar, fuente, n, carpeta, repetir))
            self._hilo.start()

    def detener(self):
        with self._lock:
            if not self._parar.is_set():
                self._parar.set()
                self._datos.update(fase="apagado", mensaje="Modo continuo detenido.")
            self._matar_generador()
            self.ejecutor.detener()

    def _matar_generador(self):
        p = self._proceso
        if p and p.poll() is None:
            p.terminate()

    def _generar(self, parar, n, lote):
        salida = os.path.join(AQUI, "generadas", time.strftime("%Y%m%d_%H%M%S") + f"_lote{lote}")
        self._poner(parar, fase="generando",
                    mensaje="Encendiendo el generador (la primera vez descarga varios GB)...")
        with self._lock:
            if parar.is_set():
                return []
            self._proceso = subprocess.Popen(
                [sys.executable, "-u", os.path.join(AQUI, "generador.py"),
                 "--n", str(n), "--salida", salida],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace",
                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        imagenes, cola = [], collections.deque(maxlen=8)
        for linea in self._proceso.stdout:
            linea = linea.strip()
            if linea.startswith("IMG "):
                imagenes.append(linea[4:])
                self._poner(parar, mensaje=f"Generando imágenes: {len(imagenes)}/{n}")
            elif linea:
                cola.append(linea)
                print("[generador]", linea)
        codigo = self._proceso.wait()
        if codigo != 0 and not parar.is_set():
            raise RuntimeError("El generador falló: " + " | ".join(list(cola)[-3:]))
        return imagenes

    def _correr(self, parar, fuente, n, carpeta, repetir):
        try:
            lote = 0
            while not parar.is_set():
                lote += 1
                self._poner(parar, lote=lote, resumen={})
                if fuente == "generador":
                    imagenes = self._generar(parar, n, lote)   # el proceso termina y libera memoria
                else:
                    imagenes = sorted(p for p in glob.glob(os.path.join(glob.escape(carpeta), "*"))
                                      if p.lower().endswith(EXTENSIONES))[:n]
                if parar.is_set():
                    break
                if not imagenes:
                    raise RuntimeError("No se obtuvo ninguna imagen.")
                self._procesar(parar, imagenes)
                if not repetir:
                    break
            with self._lock:
                if not parar.is_set():
                    self._datos.update(fase="terminado", mensaje="Lote terminado.")
                    parar.set()
        except Exception as ex:
            with self._lock:
                if not parar.is_set():
                    self._datos.update(fase="error", mensaje=str(ex))
                    parar.set()
                    self.ejecutor.detener()
        finally:
            if parar is self._parar:
                self._matar_generador()

    def _procesar(self, parar, imagenes):
        resumen, fallos = {}, 0
        for k, ruta in enumerate(imagenes, 1):
            if parar.is_set():
                return
            nombre = os.path.basename(ruta)
            self._poner(parar, fase="analizando", mensaje=f"Analizando {k}/{len(imagenes)}: {nombre}")
            try:
                r = self.analizar(ruta)
            except Exception as ex:
                fallos += 1
                self._poner(parar, mensaje=f"Se omite {nombre}: {ex}")
                if fallos == len(imagenes):
                    raise RuntimeError(f"No se pudo analizar ninguna imagen. Último error: {ex}")
                parar.wait(PAUSA_ENTRE)
                continue
            resumen[r["accion"]] = resumen.get(r["accion"], 0) + 1
            with self._lock:                  # revisar y mover sin que "detener" se cuele en medio
                if parar.is_set():
                    return
                self._n_resultado += 1
                self.resultado = dict(r, nombre=nombre, posicion=f"{k}/{len(imagenes)}")
                self._datos.update(fase="ejecutando", resumen=dict(resumen),
                                   mensaje=f"Imagen {k}/{len(imagenes)}: {r['accion'].replace('_', ' ')}")
                self.ejecutor.ejecutar(r["pasos"])
            if not r["pasos"]:
                parar.wait(PAUSA_ALTO)
            while not parar.is_set() and self.ejecutor.estado()["activo"]:
                parar.wait(0.05)
            parar.wait(PAUSA_ENTRE)
