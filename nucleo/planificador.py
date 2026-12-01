"""
R5 · PLANIFICACIÓN: A* y D* Lite sobre la rejilla de costos (8 vecinos, esquinas no atravesables).

  * A*       : planifica desde cero. Simple y óptimo.
  * D* Lite  : reutiliza el trabajo previo; al cambiar el mapa solo repara lo necesario.
Costo de un paso entre celdas a y b = distancia (1 ó √2) · (costo(a) + costo(b)) / 2
Las coordenadas son (fila, columna) = (i, j).
"""
import heapq, math
import numpy as np
from config import COSTO_SEGURO_MAX

INF = math.inf
VECINOS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
SQRT2 = math.sqrt(2)


def _paso(mapa, a, b):
    """Costo de ir de a a b (celdas adyacentes). inf si no se puede."""
    ca, cb = mapa[a], mapa[b]
    if math.isinf(cb) or math.isinf(ca):
        return INF
    di, dj = b[0] - a[0], b[1] - a[1]
    if di != 0 and dj != 0:                                  # diagonal: no cortar esquinas de obstáculos
        if math.isinf(mapa[a[0] + di, a[1]]) or math.isinf(mapa[a[0], a[1] + dj]):
            return INF
        return SQRT2 * (ca + cb) / 2
    return (ca + cb) / 2


def _vecinos(mapa, s):
    n, m = mapa.shape
    for di, dj in VECINOS:
        i, j = s[0] + di, s[1] + dj
        if 0 <= i < n and 0 <= j < m:
            yield (i, j)


def _heur_fn(mapa):
    finitos = mapa[np.isfinite(mapa)]
    escala = min(1.0, float(finitos.min())) if finitos.size else 1.0   # admisible

    def h(a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return escala * ((dx + dy) + (SQRT2 - 2) * min(dx, dy))        # distancia octil
    return h


def astar(mapa, inicio, meta, stats=None):
    """-> (ruta [(i,j),...], costo) ; ([], inf) si no hay ruta.  stats (dict opcional): guarda "expansiones"."""
    inicio, meta = tuple(inicio), tuple(meta)
    h = _heur_fn(mapa)
    g = {inicio: 0.0}; padre = {}; cerrado = set()
    abierta = [(h(inicio, meta), 0, inicio)]; cnt = 0
    while abierta:
        _, _, u = heapq.heappop(abierta)
        if u in cerrado:
            continue
        if u == meta:
            if stats is not None: stats["expansiones"] = len(cerrado) + 1
            ruta = [u]
            while ruta[-1] in padre:
                ruta.append(padre[ruta[-1]])
            return ruta[::-1], g[u]
        cerrado.add(u)
        for v in _vecinos(mapa, u):
            c = _paso(mapa, u, v)
            if math.isinf(c) or v in cerrado:
                continue
            ng = g[u] + c
            if ng < g.get(v, INF):
                g[v] = ng; padre[v] = u; cnt += 1
                heapq.heappush(abierta, (ng + h(v, meta), cnt, v))
    if stats is not None: stats["expansiones"] = len(cerrado)
    return [], INF


class DStarLite:
    """D* Lite (Koenig & Likhachev, 2002) con cola de prioridad perezosa."""

    def __init__(self, mapa, inicio, meta):
        self.mapa = np.array(mapa, float)
        self.n, self.m = self.mapa.shape
        self.inicio, self.meta = tuple(inicio), tuple(meta)
        self.ultimo = self.inicio
        self.km = 0.0
        self.h = _heur_fn(self.mapa)
        self.g = np.full((self.n, self.m), INF); self.rhs = np.full((self.n, self.m), INF)
        self.cola = []; self.en_cola = {}
        self.expansiones = 0                     # vértices procesados (para comparar con A*)
        self.rhs[self.meta] = 0.0
        self._insertar(self.meta)

    # -- utilidades
    def _clave(self, u):
        v = min(self.g[u], self.rhs[u])
        return (v + self.h(self.inicio, u) + self.km, v)

    def _insertar(self, u):
        k = self._clave(u); self.en_cola[u] = k; heapq.heappush(self.cola, (k, u))

    def _tope(self):
        while self.cola:
            k, u = self.cola[0]
            if self.en_cola.get(u) == k:
                return k, u
            heapq.heappop(self.cola)
        return (INF, INF), None

    def _actualizar(self, u):
        if u != self.meta:
            self.rhs[u] = min((_paso(self.mapa, u, v) + self.g[v] for v in _vecinos(self.mapa, u)), default=INF)
        self.en_cola.pop(u, None)
        if self.g[u] != self.rhs[u]:
            self._insertar(u)

    def _calcular(self):
        while True:
            k, u = self._tope()
            if u is None or not (k < self._clave(self.inicio) or self.rhs[self.inicio] != self.g[self.inicio]):
                break
            heapq.heappop(self.cola); self.en_cola.pop(u, None)
            self.expansiones += 1
            k_nueva = self._clave(u)
            if k < k_nueva:
                self._insertar(u)
            elif self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for v in _vecinos(self.mapa, u): self._actualizar(v)
            else:
                self.g[u] = INF
                for v in [u, *_vecinos(self.mapa, u)]: self._actualizar(v)

    # -- API
    def calcular_ruta(self):
        """-> (ruta, costo) desde la posición actual; ([], inf) si no hay."""
        self._calcular()
        if math.isinf(self.g[self.inicio]):
            return [], INF
        ruta = [self.inicio]; costo = 0.0; s = self.inicio
        for _ in range(self.n * self.m + 5):
            if s == self.meta:
                return ruta, costo
            sig, mejor = None, INF
            for v in _vecinos(self.mapa, s):
                val = _paso(self.mapa, s, v) + self.g[v]
                if val < mejor: mejor, sig = val, v
            if sig is None: break
            costo += _paso(self.mapa, s, sig); s = sig; ruta.append(s)
        return [], INF

    def mover_inicio(self, nuevo):
        """El rover avanzó a otra celda."""
        self.inicio = tuple(nuevo)

    def actualizar_mapa(self, mapa_nuevo):
        """Llegó un mapa nuevo (nuevo frame): solo se reparan las celdas que cambiaron."""
        mapa_nuevo = np.array(mapa_nuevo, float)
        cambio = ~((mapa_nuevo == self.mapa) | (np.isinf(mapa_nuevo) & np.isinf(self.mapa)))
        if not cambio.any():
            return
        self.km += self.h(self.ultimo, self.inicio); self.ultimo = self.inicio
        self.mapa = mapa_nuevo; self.h = _heur_fn(self.mapa)
        afectadas = set()
        for i, j in zip(*np.where(cambio)):               # celdas cuyo costo de arista pudo cambiar
            for di in range(-2, 3):
                for dj in range(-2, 3):
                    a, b = i + di, j + dj
                    if 0 <= a < self.n and 0 <= b < self.m: afectadas.add((a, b))
        for u in afectadas: self._actualizar(u)


def mejor_meta(mapa, inicio, candidatas=None):
    """
    Elige la meta alcanzable de menor costo entre las candidatas (por defecto, toda la fila superior de la
    rejilla = "lo más lejos que el rover ve hacia adelante"). Desempata prefiriendo el centro.
    -> (meta, costo) ; (None, inf) si ninguna candidata es alcanzable.
    """
    mapa = np.array(mapa, float); n, m = mapa.shape
    inicio = tuple(inicio)
    if math.isinf(mapa[inicio]): mapa[inicio] = 1.0
    candidatas = candidatas if candidatas is not None else [(0, j) for j in range(m)]
    mejor = (None, INF, INF)
    for c in candidatas:
        c = tuple(c)
        if math.isinf(mapa[c]): continue
        _, costo = astar(mapa, inicio, c)
        if math.isinf(costo): continue
        if (costo, abs(c[1] - m // 2)) < (mejor[1], mejor[2]):
            mejor = (c, costo, abs(c[1] - m // 2))
    return mejor[0], mejor[1]


def _resumen(mapa, ruta, costo, algoritmo, motivo=""):
    encontrada = len(ruta) > 0 and not math.isinf(costo)
    costos_ruta = [float(mapa[c]) for c in ruta] if encontrada else []
    # el inicio no cuenta: el rover ya está ahí
    peligrosas = sum(1 for c in costos_ruta[1:] if c > COSTO_SEGURO_MAX)
    return {"algoritmo": algoritmo, "encontrada": encontrada,
            "segura": bool(encontrada and peligrosas == 0),
            "ruta": [[int(i), int(j)] for i, j in ruta], "costo": round(float(costo), 4) if encontrada else None,
            "celdas_peligrosas_en_ruta": peligrosas,
            "motivo": motivo if not encontrada else ("" if peligrosas == 0 else "la ruta cruza celdas de costo alto")}


def planificar_ruta(mapa, inicio, meta, algoritmo="astar"):
    """Interfaz de R5. algoritmo: "astar" | "dstar". Devuelve dict listo para JSON."""
    mapa = np.array(mapa, float)
    n, m = mapa.shape
    for nombre, p in (("inicio", inicio), ("meta", meta)):
        if not (0 <= p[0] < n and 0 <= p[1] < m):
            raise ValueError(f"{nombre} {tuple(p)} fuera de la rejilla {n}x{m}")
    if math.isinf(mapa[tuple(inicio)]):      # el rover ya está ahí: su celda no puede bloquearlo
        mapa[tuple(inicio)] = 1.0
    if math.isinf(mapa[tuple(meta)]):
        return _resumen(mapa, [], INF, algoritmo, "la meta es un obstáculo")
    if algoritmo == "astar":
        ruta, costo = astar(mapa, inicio, meta)
    elif algoritmo == "dstar":
        ruta, costo = DStarLite(mapa, inicio, meta).calcular_ruta()
    else:
        raise ValueError("algoritmo debe ser 'astar' o 'dstar'")
    return _resumen(mapa, ruta, costo, algoritmo, "sin ruta segura: no hay camino libre de obstáculos")