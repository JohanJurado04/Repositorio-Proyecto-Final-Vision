"""
Trayectoria de AVANCE (sin meta fija) y su dibujo en PERSPECTIVA (estilo guías de cámara de reversa).

  1. frontera_de_avance : el sistema decide solo "hasta dónde conviene avanzar" mirando el mapa de costos.
  2. planificar_avance  : llega a esa frontera con A* o D* Lite. No hay destino dado por nadie.
  3. construir_corredor : convierte la ruta (celdas) en un corredor suave con ancho que se achica con la distancia.
  4. dibujar_corredor   : pinta el corredor sobre la imagen: bordes verde / amarillo / rojo según el terreno,
                          marcas de distancia aproximada y flechas.

Importante: la profundidad es una APROXIMACIÓN geométrica (suelo plano, cámara a altura conocida, horizonte
supuesto). Sirve para dar la sensación y el orden de magnitud de las distancias, no para medirlas.
"""
import heapq, math
import numpy as np
import cv2
from planificador import planificar_ruta, _paso, _vecinos, INF

VERDE, AMARILLO, ROJO = (60, 205, 90), (250, 212, 40), (238, 62, 52)      # RGB


# ------------------------------------------------------------------ 1-2. Planificación sin meta
def frontera_de_avance(mapa, inicio=None, valor_avance=8.0, penal_lateral=0.3):
    """
    Elige la celda hasta donde conviene avanzar: la que maximiza  valor_avance·filas_avanzadas − costo_del_camino
    − penal_lateral·|desvío lateral|.  Quedarse quieto vale 0, así que si avanzar no compensa (todo bloqueado o
    demasiado costoso) no hay frontera.

    valor_avance : cuánto "vale" avanzar una fila. Mayor que el costo de la roca (6) = acepta cruzar roca por avanzar;
                   menor = prefiere detenerse antes que cruzarla.
    -> (frontera (i,j) | None, info)
    """
    mapa = np.array(mapa, float)
    n, m = mapa.shape
    inicio = (n - 1, m // 2) if inicio is None else tuple(inicio)
    if math.isinf(mapa[inicio]):
        mapa[inicio] = 1.0
    dist = {inicio: 0.0}
    cola = [(0.0, inicio)]
    hecho = set()
    while cola:
        d, u = heapq.heappop(cola)
        if u in hecho:
            continue
        hecho.add(u)
        for v in _vecinos(mapa, u):
            c = _paso(mapa, u, v)
            if math.isinf(c):
                continue
            if d + c < dist.get(v, INF):
                dist[v] = d + c
                heapq.heappush(cola, (d + c, v))
    mejor, mejor_u = None, 0.0
    for c, d in dist.items():
        avance = inicio[0] - c[0]
        if avance <= 0:
            continue
        u = valor_avance * avance - d - penal_lateral * abs(c[1] - inicio[1])
        if u > mejor_u + 1e-9:
            mejor, mejor_u = c, u
    return mejor, {"utilidad": round(mejor_u, 3), "costo": None if mejor is None else round(dist[mejor], 3),
                   "celdas_alcanzables": len(dist)}


def planificar_avance(mapa, inicio=None, algoritmo="astar", valor_avance=8.0, penal_lateral=0.3):
    """
    Trayectoria "para seguir andando": no recibe meta. Devuelve el mismo diccionario que planificar_ruta más:
    frontera, avance_celdas (filas ganadas) y hay_avance.
    """
    mapa = np.array(mapa, float)
    n, m = mapa.shape
    inicio = (n - 1, m // 2) if inicio is None else tuple(inicio)
    frontera, info = frontera_de_avance(mapa, inicio, valor_avance, penal_lateral)
    if frontera is None:
        return {"algoritmo": algoritmo, "encontrada": False, "segura": False, "ruta": [[int(inicio[0]), int(inicio[1])]],
                "costo": None, "celdas_peligrosas_en_ruta": 0, "motivo": "sin avance seguro: el terreno de adelante está bloqueado o no compensa",
                "frontera": None, "avance_celdas": 0, "hay_avance": False, "inicio": [int(inicio[0]), int(inicio[1])]}
    plan = planificar_ruta(mapa, inicio, frontera, algoritmo)
    plan.update({"frontera": [int(frontera[0]), int(frontera[1])], "avance_celdas": int(inicio[0] - frontera[0]),
                 "hay_avance": bool(plan["encontrada"]), "inicio": [int(inicio[0]), int(inicio[1])]})
    return plan


# ------------------------------------------------------------------ 3. Geometría del corredor
def _suavizar(x, ventana):
    """Media móvil con reflexión impar en los extremos (conserva los extremos de la curva)."""
    x = np.asarray(x, float)
    k = max(3, int(ventana) | 1)
    if len(x) < k + 2:
        return x
    p = k // 2
    pre = 2 * x[0] - x[1:p + 1][::-1]
    pos = 2 * x[-1] - x[-p - 1:-1][::-1]
    ker = np.hanning(k + 2)[1:-1]; ker /= ker.sum()
    return np.convolve(np.concatenate([pre, x, pos]), ker, mode="valid")


def distancia_m(v, v_h, y_base, altura_camara_m, f_px):
    """Distancia al suelo para una fila de píxeles v (modelo de suelo plano): Z = f·h / (v − v_horizonte)."""
    return f_px * altura_camara_m / np.maximum(np.asarray(v, float) - v_h, 1e-3)


def construir_corredor(forma_frame, ruta, mapa, region=None, ancho_rover=0.34, horizonte=0.40,
                       altura_camara_m=2.0, fov_h_deg=96.0, n_puntos=90, distancia_max_m=30.0):
    """
    forma_frame : (alto, ancho) de la imagen donde se va a dibujar.
    ruta        : lista de celdas (i, j); la primera es la posición del rover (parte baja de la imagen).
    mapa        : matriz de costos N×M (inf = obstáculo) de esa misma rejilla.
    region      : (y0, y1, x0, x1) en píxeles de la zona que cubre la rejilla (por defecto, toda la imagen).
    distancia_max_m : el corredor no se dibuja más lejos (AI4Mars etiqueta solo hasta 30 m: más allá no hay evidencia).
    ancho_rover : ancho del corredor en la base de la imagen, como fracción del ancho de la imagen.
    horizonte   : fila del horizonte como fracción del alto (ajustar mirando dónde convergen las líneas).
    -> dict con el corredor, o None si no hay tramo que dibujar.
    """
    H, W = forma_frame[:2]
    y0, y1, x0, x1 = region if region is not None else (0, H, 0, W)
    mapa = np.array(mapa, float)
    n, m = mapa.shape
    ch, cw = (y1 - y0) / n, (x1 - x0) / m
    ruta = [tuple(p) for p in ruta]
    if len(ruta) < 2:
        return None
    v_h = horizonte * H
    v_min = v_h + 0.03 * H                                               # no se dibuja encima del horizonte
    cen = lambda i, j: (x0 + (j + 0.5) * cw, y0 + (i + 0.5) * ch)
    puntos = [(cen(*ruta[0])[0], float(y1))]                              # el corredor nace en el borde inferior
    puntos += [cen(i, j) for i, j in ruta[1:-1]]
    i_f, j_f = ruta[-1]
    puntos.append((cen(i_f, j_f)[0], y0 + i_f * ch + 0.15 * ch))          # termina cerca del borde lejano de la última celda
    P = np.array(puntos, float)
    P[:, 1] = np.maximum(P[:, 1], v_min)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if seg[-1] < 4:
        return None
    s = np.linspace(0, seg[-1], n_puntos)
    u = np.interp(s, seg, P[:, 0]); v = np.interp(s, seg, P[:, 1])
    vent = max(5, n_puntos // 5)
    u, v = _suavizar(u, vent), _suavizar(v, vent)
    v = np.minimum.accumulate(np.clip(v, v_min, y1))                      # siempre hacia el horizonte
    keep = np.r_[True, np.diff(v) < -1e-3]                                # sin tramos que no avanzan en profundidad
    u, v = u[keep], v[keep]
    f_px = (W / 2.0) / math.tan(math.radians(fov_h_deg) / 2.0)
    lejos = distancia_m(v, v_h, y1, altura_camara_m, f_px) > distancia_max_m
    if lejos.any():                                                       # recorta lo que queda más allá del alcance fiable
        corte = int(np.argmax(lejos))
        u, v = u[:max(corte, 0)], v[:max(corte, 0)]
    if len(v) < 3:
        return None

    base = max(y1 - v_h, 1.0)
    hw = np.maximum(ancho_rover * W / 2.0 * (v - v_h) / base, 1.5)       # el ancho se achica con la distancia
    izq = np.c_[u - hw, v]; der = np.c_[u + hw, v]

    def costo_en(x, y):
        i = np.clip(((y - y0) / ch).astype(int), 0, n - 1); j = np.clip(((x - x0) / cw).astype(int), 0, m - 1)
        return mapa[i, j]
    ji = np.clip(((u - hw - x0) / cw).astype(int), 0, m - 1); jd = np.clip(((u + hw - x0) / cw).astype(int), 0, m - 1)
    ii = np.clip(((v - y0) / ch).astype(int), 0, n - 1)
    c_ancho = np.array([mapa[i, a:b + 1].max() for i, a, b in zip(ii, ji, jd)])   # peor costo bajo todo el ancho
    return {"centro": np.c_[u, v], "izq": izq, "der": der, "hw": hw, "costo_izq": costo_en(izq[:, 0], v),
            "costo_der": costo_en(der[:, 0], v), "costo_ancho": c_ancho, "v_h": v_h, "y_base": float(y1), "f_px": f_px,
            "altura_camara_m": altura_camara_m, "fin_fila_celda": i_f, "n_filas": n,
            "avance_m": float(distancia_m(v[-1], v_h, y1, altura_camara_m, f_px))}


# ------------------------------------------------------------------ 4. Dibujo
def _color(costo):
    c = np.asarray(costo, float)
    return np.where(c <= 2.0, 0, np.where(c < 7.5, 1, 2))               # 0 verde, 1 amarillo, 2 rojo
_PALETA = [VERDE, AMARILLO, ROJO]


def _flecha(img, u, v, hw, tu, tv, color=(255, 255, 255), alpha=0.85):
    n = math.hypot(tu, tv) or 1.0
    c, s = -tv / n, tu / n
    base = np.array([(0, -1.0), (0.95, 0.05), (0.38, 0.05), (0.38, 0.85), (-0.38, 0.85), (-0.38, 0.05), (-0.95, 0.05)])
    base[:, 1] *= 0.6                                                    # acortada: la flecha "está en el suelo"
    R = np.array([[c, -s], [s, c]])
    pts = (base * (hw * 0.55)) @ R.T + [u, v]
    capa = img.copy(); cv2.fillPoly(capa, [pts.astype(np.int32)], color, cv2.LINE_AA)
    cv2.polylines(capa, [pts.astype(np.int32)], True, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.addWeighted(capa, alpha, img, 1 - alpha, 0, img)


def _texto(img, txt, x, y, escala, color=(255, 255, 255)):
    cv2.putText(img, txt, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, txt, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 1, cv2.LINE_AA)


def _banda(img, txt):
    H, W = img.shape[:2]
    esc = float(np.clip(W / 900, 0.45, 0.8)); (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, esc, 1)
    capa = img.copy(); cv2.rectangle(capa, (0, 0), (min(W, tw + 20), th + 16), (0, 0, 0), -1)
    cv2.addWeighted(capa, 0.55, img, 0.45, 0, img)
    cv2.putText(img, txt, (10, th + 6), cv2.FONT_HERSHEY_SIMPLEX, esc, (255, 255, 255), 1, cv2.LINE_AA)


def dibujar_corredor(frame, corredor, hud=None, mostrar_distancias=True, flechas=True, marcas_m=(2, 4, 6, 8, 12, 16, 20, 30),
                     alto_x=None, bloqueado_adelante=False):
    """Dibuja el corredor sobre una copia del frame RGB (uint8). Si corredor es None, avisa que no hay avance."""
    img = np.ascontiguousarray(frame.copy())
    H, W = img.shape[:2]
    if corredor is None:
        capa = img.copy(); cv2.rectangle(capa, (int(W * .3), int(H * .78)), (int(W * .7), int(H * .93)), ROJO, -1)
        cv2.addWeighted(capa, 0.45, img, 0.55, 0, img)
        cv2.putText(img, "SIN AVANCE SEGURO", (int(W * 0.325), int(H * 0.86)), cv2.FONT_HERSHEY_SIMPLEX, float(np.clip(W / 1000, 0.45, 0.8)),
                    (255, 255, 255), 2, cv2.LINE_AA)
        if hud: _banda(img, hud)
        return img
    cen, izq, der, hw = corredor["centro"], corredor["izq"], corredor["der"], corredor["hw"]
    K = len(cen)
    col_ancho = _color(corredor["costo_ancho"]); col_i = _color(corredor["costo_izq"]); col_d = _color(corredor["costo_der"])
    esc = (cen[:, 1] - corredor["v_h"]) / max(corredor["y_base"] - corredor["v_h"], 1.0)

    capa = img.copy()                                                    # relleno translúcido del corredor
    for k in range(K - 1):
        quad = np.array([izq[k], der[k], der[k + 1], izq[k + 1]], np.int32)
        cv2.fillPoly(capa, [quad], _PALETA[col_ancho[k]], cv2.LINE_AA)
    cv2.addWeighted(capa, 0.30, img, 0.70, 0, img)

    if mostrar_distancias:                                               # travesaños con distancia aproximada
        v_arr = cen[:, 1][::-1]
        ultimo = corredor["y_base"] + 100.0; sep = 15.0 * H / 360.0
        for z in marcas_m:
            vz = corredor["v_h"] + corredor["f_px"] * corredor["altura_camara_m"] / z
            if not (cen[-1, 1] + 2 < vz < corredor["y_base"] - 4) or ultimo - vz < sep:
                continue                                                  # sin marcas amontonadas cerca del horizonte
            ultimo = vz
            uz = np.interp(vz, v_arr, cen[:, 0][::-1]); hz = np.interp(vz, v_arr, hw[::-1])
            kz = int(np.argmin(np.abs(cen[:, 1] - vz)))
            th = max(1, int(round(4 * esc[kz])))
            p1, p2 = (int(uz - hz), int(vz)), (int(uz + hz), int(vz))
            cv2.line(img, p1, p2, (0, 0, 0), th + 2, cv2.LINE_AA); cv2.line(img, p1, p2, _PALETA[col_ancho[kz]], th, cv2.LINE_AA)
            if esc[kz] >= 0.30:                                           # sin etiquetas ilegibles lejos
                _texto(img, f"{z:g} m", uz + hz + 5, vz + 4, float(np.clip(0.55 * esc[kz] + 0.25, 0.32, 0.6)))

    for pasada in ("contorno", "color"):                                 # primero todos los contornos negros, luego los colores
        for k in range(K - 1):
            th = max(1, int(round(7 * esc[k])))
            for borde, col in ((izq, col_i), (der, col_d)):
                a_, b_ = tuple(borde[k].astype(int)), tuple(borde[k + 1].astype(int))
                if pasada == "contorno":
                    cv2.line(img, a_, b_, (0, 0, 0), th + 2, cv2.LINE_AA)
                else:
                    cv2.line(img, a_, b_, _PALETA[col[k]], th, cv2.LINE_AA)
    for k in range(0, K - 1, 4):                                         # eje central discontinuo
        cv2.line(img, tuple(cen[k].astype(int)), tuple(cen[min(k + 2, K - 1)].astype(int)), (255, 255, 255), 1, cv2.LINE_AA)

    if flechas:
        for fr in (0.18, 0.50):
            k = int(fr * (K - 1)); k2 = min(k + 3, K - 1)
            tu, tv = cen[k2] - cen[k]
            _flecha(img, cen[k, 0], cen[k, 1], hw[k], tu, tv)

    if bloqueado_adelante:                                               # línea de ALTO al final del tramo libre
        k = K - 1; p1, p2 = (int(izq[k][0]), int(cen[k][1])), (int(der[k][0]), int(cen[k][1]))
        cv2.line(img, p1, p2, (0, 0, 0), 7, cv2.LINE_AA); cv2.line(img, p1, p2, ROJO, 5, cv2.LINE_AA)
        _texto(img, "ALTO", cen[k][0] - 18, cen[k][1] - 8, 0.5, (255, 220, 220))
    if hud:
        _banda(img, hud)
    return img


# ------------------------------------------------------------------ 5. Coherencia entre lo dibujado y la decisión
FRAC_ROJO_PRECAUCION, FRAC_AMARILLO_PRECAUCION = 0.10, 0.50
_SEVERIDAD = {"avanzar": 0, "avanzar_con_precaucion": 1, "detenerse": 2}


def resumen_corredor(cor):
    """Qué tan despejado está el corredor dibujado: fracción de su largo en rojo / amarillo y alcance en metros."""
    if cor is None:
        return {"frac_rojo": 1.0, "frac_amarillo": 0.0, "avance_m": 0.0}
    c = _color(cor["costo_ancho"])
    return {"frac_rojo": float((c == 2).mean()), "frac_amarillo": float((c == 1).mean()), "avance_m": float(cor["avance_m"])}


def accion_con_corredor(accion_plan, cor):
    """
    La acción del planificador mira solo las celdas de la ruta; el corredor mira todo el ancho del rover.
    Se queda con la más prudente de las dos, para que lo que se ve dibujado y lo que se decide coincidan.
    """
    if cor is None:
        return "detenerse"
    r = resumen_corredor(cor)
    if r["frac_rojo"] >= FRAC_ROJO_PRECAUCION or r["frac_amarillo"] >= FRAC_AMARILLO_PRECAUCION:
        por_corredor = "avanzar_con_precaucion"
    else:
        por_corredor = "avanzar"
    return max(accion_plan, por_corredor, key=lambda a: _SEVERIDAD[a])


# ------------------------------------------------------------------ 6. Horizonte (experimental)
def estimar_horizonte(frame, minimo=0.15, maximo=0.85):
    """
    Estima la fila del horizonte (fracción del alto) buscando el salto de brillo más marcado entre cielo y suelo.
    Heurística: funciona con imágenes que muestran cielo; devuelve None si no hay un salto claro.
    """
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fila = cv2.GaussianBlur(g.mean(axis=1, keepdims=True), (1, 0), sigmaX=0.1, sigmaY=max(2, g.shape[0] / 60))[:, 0]
    d = np.abs(np.gradient(fila))
    a, b = int(minimo * len(d)), int(maximo * len(d))
    k = a + int(np.argmax(d[a:b]))
    return (k / len(d)) if d[k] > 3.0 * (np.median(d[a:b]) + 1e-3) and d[k] > 0.6 else None