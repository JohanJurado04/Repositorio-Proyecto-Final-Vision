"""Rover: imagen -> modelo -> órdenes -> rover digital y ESP32.   Abrir http://127.0.0.1:5000"""
import base64
import os
import sys

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "nucleo"))
RUTA_MODELO = os.path.join(AQUI, "modelos", "modelo_terreno.joblib")

from control import ORDENES_MANUALES, Ejecutor, ruta_a_ordenes   # noqa: E402
from enlace_esp32 import EnlaceESP32                              # noqa: E402
from pipeline import analizar                                     # noqa: E402
from mision import Mision                                        # noqa: E402
from preproceso import redimensionar                              # noqa: E402
from trayectoria import accion_con_corredor, construir_corredor, estimar_horizonte  # noqa: E402
import visualizacion as vz                                        # noqa: E402

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
ejecutor = Ejecutor()
enlace = EnlaceESP32(ejecutor.estado)
ultimo = {"id": 0, "pasos": []}


@app.before_request
def proteger():
    # Evita que otra página web abierta en el navegador mande órdenes al rover
    if request.method == "POST" and request.headers.get("X-Rover") != "1":
        return jsonify(error="Petición no permitida"), 403


def a_data_url(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@app.get("/")
def inicio():
    return send_from_directory(os.path.join(AQUI, "static"), "index.html")


@app.get("/api/estado")
def estado():
    return jsonify(rover=ejecutor.estado(), esp32=enlace.info(), modelo=os.path.isfile(RUTA_MODELO),
                   mision=mision.info())


def analizar_frame(frame, h="auto"):
    """Imagen RGB -> acción, órdenes de ruedas e imágenes para la interfaz."""
    # Igual que la sección 9 del notebook: horizonte automático (0.15 si no hay cielo)
    horizonte = (estimar_horizonte(frame) or 0.15) if h == "auto" else min(max(float(h), 0.0), 0.85)
    r = analizar(frame, horizonte=horizonte, ruta_modelo=RUTA_MODELO)
    chico = redimensionar(frame)
    mapa = np.array([[np.inf if x is None else x for x in f] for f in r["mapa_costos"]], float)
    corredor = (construir_corredor(chico.shape, r["ruta"], mapa, horizonte=horizonte or 0.40)
                if len(r["ruta"]) > 1 else None)
    # La más prudente entre el planificador y el corredor (todo el ancho del rover)
    accion = accion_con_corredor(r["accion"], corredor)
    return {"accion": accion, "alerta": r["alerta"], "horizonte": round(horizonte, 2),
            "pasos": ruta_a_ordenes(r["ruta"], accion),
            "imagenes": {"clases": a_data_url(vz.dibujar(chico, r)),
                         "trayectoria": a_data_url(vz.dibujar_perspectiva(chico, r))}}


def analizar_archivo(ruta):
    # np.fromfile admite rutas con tildes en Windows (cv2.imread no)
    bgr = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("el archivo no es una imagen válida")
    return analizar_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


mision = Mision(ejecutor, analizar_archivo)


@app.post("/api/analizar")
def api_analizar():
    mision.detener()                          # nunca seguir con la orden de una imagen anterior
    ultimo["pasos"] = []
    if not os.path.isfile(RUTA_MODELO):
        return jsonify(error="Falta modelos/modelo_terreno.joblib (ver LEEME.md)."), 400
    archivo = request.files.get("imagen")
    if archivo is None:
        return jsonify(error="No llegó ninguna imagen."), 400
    datos = np.frombuffer(archivo.read(), np.uint8)
    bgr = cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None
    if bgr is None:
        return jsonify(error="El archivo no es una imagen válida."), 400
    try:
        r = analizar_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), request.form.get("horizonte", "auto"))
    except Exception as ex:
        app.logger.exception("Error al analizar")
        return jsonify(error=f"No se pudo analizar: {ex}"), 400
    ultimo["id"] += 1
    ultimo["pasos"] = r["pasos"]
    return jsonify(id=ultimo["id"], **r)


@app.post("/api/continuo")
def api_continuo():
    d = request.get_json(silent=True) or {}
    if not os.path.isfile(RUTA_MODELO):       # comprobar antes de gastar tiempo generando
        return jsonify(error="Falta modelos/modelo_terreno.joblib (ver LEEME.md)."), 400
    fuente = d.get("fuente", "generador")
    carpeta = str(d.get("carpeta", "")).strip().strip('"')
    try:
        n = int(d.get("n", 20))
    except (TypeError, ValueError):
        return jsonify(error="La cantidad debe ser un número."), 400
    if fuente not in ("generador", "carpeta") or not 1 <= n <= 50:
        return jsonify(error="Usa entre 1 y 50 imágenes por lote."), 400
    if fuente == "carpeta" and not os.path.isdir(carpeta):
        return jsonify(error="Esa carpeta no existe en este computador."), 400
    ultimo["pasos"] = []
    ejecutor.detener()
    try:
        mision.iniciar(fuente, n, carpeta, bool(d.get("repetir", True)))
    except RuntimeError as ex:
        return jsonify(error=str(ex)), 409
    return jsonify(ok=True)


@app.get("/api/resultado")
def api_resultado():
    return jsonify(mision.resultado or {})


@app.post("/api/ejecutar")
def api_ejecutar():
    if (request.get_json(silent=True) or {}).get("id") != ultimo["id"] or not ultimo["pasos"]:
        return jsonify(error="No hay una ruta vigente para ejecutar."), 400
    mision.detener()
    ejecutor.ejecutar(ultimo["pasos"])
    return jsonify(ok=True)


@app.post("/api/detener")
def api_detener():
    mision.detener()
    ejecutor.detener()
    return jsonify(ok=True)


@app.post("/api/manual")
def api_manual():
    orden = (request.get_json(silent=True) or {}).get("orden")
    if orden not in ORDENES_MANUALES:
        return jsonify(error="Orden desconocida"), 400
    izq, der = ORDENES_MANUALES[orden]
    mision.detener()
    ejecutor.ejecutar([{"orden": orden, "izq": izq, "der": der, "ms": 1500}])
    return jsonify(ok=True)


@app.get("/api/puertos")
def api_puertos():
    try:
        from serial.tools import list_ports
        return jsonify([p.device for p in list_ports.comports()])
    except ImportError:
        return jsonify([])


@app.post("/api/conectar")
def api_conectar():
    d = request.get_json(silent=True) or {}
    mision.detener()
    ejecutor.detener()
    try:
        enlace.conectar(d.get("modo", "simulado"), d.get("destino", ""))
    except Exception as ex:
        return jsonify(error=f"No se pudo conectar: {ex}"), 400
    return jsonify(ok=True)


if __name__ == "__main__":
    print("Abre http://127.0.0.1:5000 en tu navegador")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
