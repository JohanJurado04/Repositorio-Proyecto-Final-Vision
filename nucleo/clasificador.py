"""
R3 · INFERENCIA: clasificar el terreno de cada celda.
Salida exacta por celda (contrato):  {"ij": [i, j], "clase": "suelo"|"roca"|"riesgo", "score": 0..1}
"""
import joblib
import numpy as np
import caracteristicas as car
from config import UMBRAL_RIESGO


class ClasificadorTerreno:
    def __init__(self, ruta_modelo="modelos/modelo_terreno.joblib"):
        d = joblib.load(ruta_modelo)
        self.km = d["kmeans"]
        self.modelo = d["modelo"]
        self.clases = list(self.modelo.classes_)
        self.metricas = d.get("metricas_test", {})

    def _decidir(self, probs):
        p = dict(zip(self.clases, probs))
        if "riesgo" in p:                         # modelo de 3 clases (AI4Mars)
            c = str(max(p, key=p.get)); return c, float(p[c])
        pr = float(p["roca"])                     # modelo de 2 clases: riesgo = roca muy segura
        if pr >= UMBRAL_RIESGO: return "riesgo", pr
        if pr >= 0.5: return "roca", pr
        return "suelo", 1.0 - pr

    def clasificar_celdas(self, celdas):
        """celdas: uint8 (N, M, R, R, 3) -> lista de N*M dicts (orden por filas)."""
        celdas = np.asarray(celdas)
        n, m = celdas.shape[:2]
        grises = [car.a_gris(c) for c in celdas.reshape(n * m, *celdas.shape[2:])]
        return self.clasificar_grises(grises, m)

    def clasificar_grises(self, grises, m):
        """Lista de celdas ya en gris (R, R), rejilla de m columnas -> lista de dicts (orden por filas)."""
        P = self.modelo.predict_proba(car.vectores_grises(grises, self.km))
        salida = []
        for k, (probs, g) in enumerate(zip(P, grises)):
            clase, score = self._decidir(probs)
            if car.gris_vacio(g):                 # sin información -> score 0 => "desconocida" en R4
                clase, score = "suelo", 0.0
            salida.append({"ij": [k // m, k % m], "clase": clase, "score": round(float(score), 4)})
        return salida

    def clasificar_celda(self, celda, ij=(0, 0)):
        """Una sola celda uint8 (R, R, 3)."""
        r = self.clasificar_celdas(np.asarray(celda)[None, None])[0]
        r["ij"] = [int(ij[0]), int(ij[1])]
        return r