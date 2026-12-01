"""R2 · PREPROCESO: frame RGB -> tensor de celdas uint8 + geometría de la rejilla."""
import cv2
import numpy as np
from config import LADO_MAX, CELDA_PX, CELDA_RES


def cargar_frame(ruta):
    """Lee un JPG/PNG y lo devuelve como RGB uint8 (H, W, 3). Rechaza archivos ilegibles."""
    img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Archivo ilegible o no es una imagen: {ruta}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def validar_frame(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("El frame debe ser un arreglo RGB de forma (H, W, 3)")
    if frame.dtype != np.uint8:
        raise ValueError("El frame debe ser uint8")
    if min(frame.shape[:2]) < CELDA_PX:
        raise ValueError("Imagen demasiado pequeña para armar la rejilla")


def redimensionar(frame, lado_max=LADO_MAX):
    h, w = frame.shape[:2]
    s = lado_max / max(h, w)
    if s < 1:
        frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return frame


def preparar_celdas(frame, celda_px=CELDA_PX, lado_max=LADO_MAX, res=CELDA_RES):
    """
    Entrada : frame RGB (ndarray) o ruta a un JPG/PNG.
    Salida  : (celdas, info)
        celdas : uint8 (filas, cols, res, res, 3)
        info   : {"filas","cols","forma_imagen","limites"}  limites[i][j] = (y0, y1, x0, x1)
    """
    if isinstance(frame, (str, bytes)) or hasattr(frame, "__fspath__"):
        frame = cargar_frame(frame)
    validar_frame(frame)
    img = redimensionar(frame, lado_max)
    h, w = img.shape[:2]
    filas = max(1, int(round(h / celda_px)))
    cols = max(1, int(round(w / celda_px)))
    ys = np.linspace(0, h, filas + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)

    celdas = np.zeros((filas, cols, res, res, 3), np.uint8)
    limites = [[None] * cols for _ in range(filas)]
    for i in range(filas):
        for j in range(cols):
            y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
            limites[i][j] = (int(y0), int(y1), int(x0), int(x1))
            celdas[i, j] = cv2.resize(img[y0:y1, x0:x1], (res, res), interpolation=cv2.INTER_AREA)
    return celdas, {"filas": filas, "cols": cols, "forma_imagen": img.shape, "limites": limites,
                    "imagen": img}