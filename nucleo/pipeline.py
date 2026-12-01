"""
Integración local:  analizar(frame, inicio, meta) -> dict (JSON)
R2 preparar_celdas -> R3 clasificar -> R4 mapa de costos -> R5 ruta.
"""
from clasificador import ClasificadorTerreno
from mapa_costos import construir_mapa_costos
from planificador import planificar_ruta
from trayectoria import planificar_avance
from preproceso import preparar_celdas

_CACHE = {}


def _clasificador(ruta_modelo):
    if ruta_modelo not in _CACHE:
        _CACHE[ruta_modelo] = ClasificadorTerreno(ruta_modelo)
    return _CACHE[ruta_modelo]


def analizar(frame, inicio=None, meta=None, ruta_modelo="modelos/modelo_terreno.joblib",
             algoritmo="astar", horizonte=None, **kw_costos):
    """
    frame : ndarray RGB uint8 (H,W,3) o ruta a JPG/PNG.
    inicio : (fila, col). Por defecto, el centro de la fila inferior (el rover mira hacia adelante).
    meta   : (fila, col) o None. Si es None NO hay destino: el sistema decide hasta dónde conviene avanzar
             (frontera de avance) y arma la trayectoria para seguir andando.
    horizonte : fila del horizonte como fracción del alto (0.4 = 40 % desde arriba) o None. Las filas de la rejilla que
             quedan por encima NO son terreno (cielo): se marcan como obstáculo para que nunca se planee ahí.
    """
    celdas, info = preparar_celdas(frame)
    filas, cols = info["filas"], info["cols"]
    inicio = tuple(inicio) if inicio is not None else (filas - 1, cols // 2)
    meta_automatica = meta is None

    preds = _clasificador(ruta_modelo).clasificar_celdas(celdas)
    mapa, extra = construir_mapa_costos(preds, filas, cols, devolver_info=True, **kw_costos)
    primera_fila_terreno = 0
    if horizonte is not None:
        for i in range(filas):
            if (i + 0.5) / filas < horizonte:
                mapa[i, :] = float("inf")
                primera_fila_terreno = i + 1
    if meta_automatica:
        plan = planificar_avance(mapa, inicio, algoritmo)
        meta = tuple(plan["frontera"]) if plan["frontera"] is not None else inicio
    else:
        meta = tuple(meta)
        plan = planificar_ruta(mapa, inicio, meta, algoritmo)
        plan.update({"frontera": None, "avance_celdas": int(inicio[0] - meta[0]), "hay_avance": plan["encontrada"]})
    # Decisión que se entrega al control del rover (R6)
    if not plan["encontrada"] or (meta_automatica and not plan.get("hay_avance")):
        accion = "detenerse"                       # sin ruta segura: pedir otra vista / apoyo desde Tierra
    elif plan["segura"]:
        accion = "avanzar"
    else:
        accion = "avanzar_con_precaucion"          # hay ruta, pero cruza celdas de costo alto
    waypoint = plan["ruta"][1] if len(plan["ruta"]) > 1 else None
    return {
        "rejilla": [filas, cols], "inicio": list(inicio), "meta": list(meta),
        "celdas": preds,                                             # salida exacta de R3
        "mapa_costos": [[None if x == float("inf") else round(float(x), 3) for x in fila] for fila in mapa],  # null = obstáculo
        "desconocidas": [[int(i), int(j)] for i, j in zip(*extra["desconocidas"].nonzero())],
        "ruta": plan["ruta"], "costo": plan["costo"], "ruta_encontrada": plan["encontrada"],
        "ruta_segura": plan["segura"], "alerta": "" if plan["segura"] else (plan["motivo"] or "sin ruta segura"),
        "algoritmo": algoritmo,
        "meta_automatica": meta_automatica, "frontera": plan.get("frontera"), "avance_celdas": plan.get("avance_celdas", 0),
        "accion": accion, "siguiente_waypoint": waypoint, "horizonte": horizonte, "primera_fila_terreno": primera_fila_terreno,
    }