"""Parámetros compartidos por todos los módulos (contrato del sistema)."""
import math

# ---- R2 Preproceso ---------------------------------------------------------
LADO_MAX = 480        # lado mayor máximo de la imagen (px)
CELDA_PX = 80         # tamaño aproximado de cada celda de la rejilla (px)
CELDA_RES = 80        # cada celda se reescala a CELDA_RES x CELDA_RES (tensor uint8 fijo)

# ---- R3 Inferencia ---------------------------------------------------------
CLASES = ("suelo", "roca", "riesgo")
# AI4Mars (valor del píxel -> clase del contrato). Editable: es una decisión de diseño.
#   0 soil (suelo)  1 bedrock (roca madre)  2 sand (arena)  3 big rock (roca grande)   255 = sin etiqueta
MAPEO_AI4MARS = {0: "suelo", 1: "roca", 2: "riesgo", 3: "riesgo"}
UMBRAL_RIESGO = 0.85   # solo se usa si el modelo NO tiene clase "riesgo" (modelo de 2 clases)
FRACCION_OSCURA_MAX = 0.35  # celda con más de esta fracción de píxeles negros = sin información

# ---- R4 Posproceso ---------------------------------------------------------
SCORE_MIN = 0.60            # score menor => celda desconocida (ajustar con la tabla del notebook)
COSTOS = {"suelo": 1.0, "roca": 6.0, "riesgo": math.inf}
COSTO_DESCONOCIDO = 4.0     # celda sin confianza: se puede cruzar pero cuesta
RADIO_ROVER_CELDAS = 1      # radio del rover en celdas (inflado de obstáculos)
COSTO_INFLADO = 8.0         # costo mínimo de las celdas vecinas a un obstáculo

# ---- R5 Planificación ------------------------------------------------------
COSTO_SEGURO_MAX = 4.0      # una ruta es "segura" si ninguna celda cuesta más que esto