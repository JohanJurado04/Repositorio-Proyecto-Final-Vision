"""Dibuja clases, scores y ruta sobre el frame (devuelve una imagen RGB)."""
import cv2
import numpy as np
from preproceso import preparar_celdas

COLOR = {"suelo": (90, 200, 90), "roca": (255, 140, 60), "riesgo": (230, 60, 60)}   # RGB


def dibujar(frame, r, mostrar_scores=True):
    _, info = preparar_celdas(frame)
    img = info["imagen"].copy(); capa = img.copy()
    desc = {tuple(d) for d in r["desconocidas"]}
    for c in r["celdas"]:
        i, j = c["ij"]; y0, y1, x0, x1 = info["limites"][i][j]
        cv2.rectangle(capa, (x0, y0), (x1, y1), (170, 170, 170) if (i, j) in desc else COLOR[c["clase"]], -1)
    img = cv2.addWeighted(capa, 0.4, img, 0.6, 0)
    for c in r["celdas"]:
        i, j = c["ij"]; y0, y1, x0, x1 = info["limites"][i][j]
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
        if mostrar_scores:
            cv2.putText(img, f'{c["score"]:.2f}', (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    pts = []
    for i, j in r["ruta"]:
        y0, y1, x0, x1 = info["limites"][i][j]; pts.append(((x0 + x1) // 2, (y0 + y1) // 2))
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 255, 0), 3)
    if pts:
        cv2.circle(img, pts[0], 7, (0, 80, 255), -1); cv2.circle(img, pts[-1], 7, (255, 255, 0), -1)
    return img


def dibujar_perspectiva(frame, r, region=None, **cam):
    """
    Corredor en perspectiva sobre el frame a partir del resultado de analizar().
    cam: ancho_rover, horizonte, altura_camara_m, fov_h_deg, distancia_max_m, mostrar_distancias, flechas
    Devuelve la imagen RGB; la acción mostrada ya incluye lo que se ve en el corredor.
    """
    from trayectoria import construir_corredor, dibujar_corredor, accion_con_corredor
    mapa = np.array([[np.inf if x is None else x for x in fila] for fila in r["mapa_costos"]], float)
    cam.setdefault("horizonte", r.get("horizonte") or 0.40)
    cor_kw = {k: cam.pop(k) for k in ("ancho_rover", "horizonte", "altura_camara_m", "fov_h_deg", "distancia_max_m") if k in cam}
    cor = construir_corredor(frame.shape, r["ruta"], mapa, region=region, **cor_kw) if r["ruta"] and len(r["ruta"]) > 1 else None
    bloq = bool(cor is not None and r.get("frontera") is not None and r["frontera"][0] > r.get("primera_fila_terreno", 0))   # ALTO solo si lo corta un obstáculo, no el horizonte
    accion = accion_con_corredor(r["accion"], cor)
    hud = f"accion: {accion}" + (f"  |  avance libre ~{cor['avance_m']:.0f} m" if cor else "")
    return dibujar_corredor(frame, cor, hud=hud, bloqueado_adelante=bloq, **cam)