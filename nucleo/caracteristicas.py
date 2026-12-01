"""
Características de una celda (idénticas en entrenamiento e inferencia).

  * SIFT denso: descriptores en una malla fija dentro de la celda (una celda lisa también produce
    descriptores; el SIFT clásico no detecta puntos ahí).
  * Bag of Visual Words: cada descriptor se asigna a su palabra visual (MiniBatchKMeans).
  * Estadísticas de textura en escala de grises.
Solo escala de grises: las Navcam son casi monocromáticas y así el modelo no depende del color.
"""
import cv2
import numpy as np
from config import CELDA_RES, FRACCION_OSCURA_MAX

_SIFT = None
_PASO = CELDA_RES // 5
_KPS = [cv2.KeyPoint(float(x), float(y), 24.0)
        for y in range(_PASO, CELDA_RES, _PASO) for x in range(_PASO, CELDA_RES, _PASO)]  # 4x4 = 16
N_STATS = 8


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def a_gris(celda):
    return cv2.cvtColor(celda, cv2.COLOR_RGB2GRAY)


def fraccion_oscura(gris):
    return float((gris < 20).mean())


def gris_vacio(gris):
    """Franja negra del sensor / borde sin información."""
    return fraccion_oscura(gris) > FRACCION_OSCURA_MAX


def es_celda_vacia(celda):
    return gris_vacio(a_gris(celda))


def descriptores_densos(gris):
    _, des = _sift().compute(gris, list(_KPS))
    return des.astype(np.float32)          # (16, 128)


def estadisticas(gris):
    g = gris.astype(np.float32)
    media = g.mean() + 1.0
    rel = g / media                                   # contraste relativo (menos sensible a la exposición)
    gx = cv2.Sobel(rel, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(rel, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = np.arctan2(gy, gx)
    hist, _ = np.histogram(ang, bins=8, range=(-np.pi, np.pi), weights=mag)
    p = hist / (hist.sum() + 1e-8)
    entropia = -(p * np.log(p + 1e-8)).sum()
    g2 = cv2.resize(rel, (CELDA_RES // 2, CELDA_RES // 2), interpolation=cv2.INTER_AREA)
    mag2 = np.sqrt(cv2.Sobel(g2, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g2, cv2.CV_32F, 0, 1) ** 2)
    lap = cv2.Laplacian(rel, cv2.CV_32F).var()
    return np.array([
        np.log(rel.std() + 1e-4), mag.mean(), np.percentile(mag, 90), (mag > 0.25).mean(),
        np.log1p(lap * 100), entropia, mag2.mean() / (mag.mean() + 1e-6), fraccion_oscura(gris),
    ], np.float32)


def descriptores_y_estadisticas(grises):
    """Lista de celdas en gris -> (descriptores (N,16,128), estadísticas (N,8)). Es lo más caro: se calcula una vez."""
    des = np.stack([descriptores_densos(g) for g in grises])
    S = np.vstack([estadisticas(g) for g in grises])
    return des, S


def bovw_desde_descriptores(des, kmeans):
    N, P, D = des.shape
    K = kmeans.n_clusters
    palabras = kmeans.predict(des.reshape(-1, D)).reshape(N, P)
    H = np.zeros((N, K), np.float32)
    for p in range(P):
        np.add.at(H, (np.arange(N), palabras[:, p]), 1.0)
    H = np.sqrt(H)
    H /= (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
    return H


def vectores_grises(grises, kmeans):
    """Lista de celdas en gris (80x80 uint8) -> matriz (N, K + N_STATS). Se usa en train e inferencia."""
    des, S = descriptores_y_estadisticas(grises)
    return np.hstack([bovw_desde_descriptores(des, kmeans), S])


def vector_celda(celda_rgb, kmeans):
    return vectores_grises([a_gris(celda_rgb)], kmeans)[0]