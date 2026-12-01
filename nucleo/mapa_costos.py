"""
R4 · POSPROCESO: predicciones por celda -> mapa de costos N x M (float, inf = obstáculo).

  1. clase -> costo (suelo bajo, roca alto, riesgo = obstáculo)
  2. score < SCORE_MIN -> celda DESCONOCIDA (costo intermedio, o inf si se pide modo conservador)
  3. inflado: las celdas vecinas a un obstáculo (radio del rover) suben de costo
"""
import math
import numpy as np
from config import (COSTOS, SCORE_MIN, COSTO_DESCONOCIDO, RADIO_ROVER_CELDAS, COSTO_INFLADO)


def construir_mapa_costos(predicciones, filas, cols, score_min=SCORE_MIN,
                          costo_desconocido=COSTO_DESCONOCIDO, radio_celdas=RADIO_ROVER_CELDAS,
                          costo_inflado=COSTO_INFLADO, inflado_duro=False, costos=None,
                          devolver_info=False):
    costos = costos or COSTOS
    mapa = np.full((filas, cols), costo_desconocido, dtype=float)
    desconocida = np.zeros((filas, cols), bool)
    for p in predicciones:
        i, j = p["ij"]
        if p["score"] < score_min:
            desconocida[i, j] = True
            mapa[i, j] = costo_desconocido
        else:
            mapa[i, j] = costos[p["clase"]]

    obst = np.isinf(mapa)
    inflada = np.zeros_like(obst)
    r = int(radio_celdas)
    if r > 0:
        for i, j in zip(*np.where(obst)):
            y0, y1, x0, x1 = max(0, i - r), min(filas, i + r + 1), max(0, j - r), min(cols, j + r + 1)
            inflada[y0:y1, x0:x1] = True
        inflada &= ~obst
        mapa[inflada] = math.inf if inflado_duro else np.maximum(mapa[inflada], costo_inflado)
    if devolver_info:
        return mapa, {"desconocidas": desconocida, "infladas": inflada}
    return mapa