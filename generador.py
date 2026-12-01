"""Generador de imágenes sintéticas de terreno marciano (SDXL-Turbo, solo texto -> imagen).

La app lo ejecuta sola en el modo continuo. También funciona por separado:
    python generador.py --n 20 --salida generadas/prueba

Cada imagen terminada se anuncia con una línea "IMG <ruta>".
"""
import argparse
import csv
import os
import random

MODEL_ID = "stabilityai/sdxl-turbo"
PASOS, GUIDANCE = 4, 0.0
ANCHO, ALTO = 512, 384
LADO_MAX = 480                     # contrato del clasificador: lado mayor <= 480 px
CALIDAD_JPG = 92

PREFIJO = "ground-level photograph taken by a Mars rover navigation camera, "
SUFIJO = "realistic, sharp focus, natural colors, Mars surface, NASA mission image"
LUCES = ["soft daylight", "low afternoon sun with long shadows",
         "dusty haze, diffuse light", "bright midday light"]
ESCENAS = {
    "estable": [
        "wide flat plain of fine reddish sand with a few tiny pebbles and a hazy horizon",
        "smooth sandy terrain with gentle low dunes stretching to distant hills",
        "compacted soil and fine gravel on a nearly flat surface under a butterscotch sky",
        "wind-swept sand ripples on a gentle slope with a faint distant ridge"],
    "rocoso": [
        "field of large angular boulders and fractured bedrock slabs scattered over sand",
        "rough rocky outcrop with sharp stones, cracks and deep shadows",
        "dense scattered rocks of many sizes covering the ground, jagged ridges",
        "layered rock outcrops and loose cobbles on reddish soil"],
    "ambiguo": [
        "sandy terrain with a few scattered medium rocks, mostly flat",
        "transition from smooth sand to a small rocky patch in the middle distance"],
}
# Proporción de cada grupo, la misma del notebook (12 : 12 : 4)
PATRON = ["estable", "rocoso", "estable", "rocoso", "estable", "rocoso", "ambiguo"]


def construir_plan(n, semilla):
    rng = random.Random(semilla)
    grupos = [PATRON[k % len(PATRON)] for k in range(n)]
    rng.shuffle(grupos)
    return [dict(archivo=f"img_{k:03d}_{g[:3]}.jpg", clase_esperada=g, seed=semilla + k,
                 prompt=f"{PREFIJO}{rng.choice(ESCENAS[g])}, {rng.choice(LUCES)}, {SUFIJO}")
            for k, g in enumerate(grupos)]


def cargar_modelo():
    import torch
    from diffusers import AutoPipelineForText2Image

    gpu = torch.cuda.is_available()
    print(f"Cargando {MODEL_ID} en {'GPU' if gpu else 'CPU (será muy lento)'}...", flush=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if gpu else torch.float32, variant="fp16")
    if gpu and torch.cuda.get_device_properties(0).total_memory < 10e9:
        pipe.enable_model_cpu_offload()          # ahorra memoria de video
    else:
        pipe = pipe.to("cuda" if gpu else "cpu")
    pipe.enable_attention_slicing()
    return pipe, torch


def main():
    ap = argparse.ArgumentParser(description="Genera un lote de imágenes de terreno marciano")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--salida", default="generadas/lote")
    ap.add_argument("--semilla", type=int, default=None, help="vacío = lote distinto cada vez")
    a = ap.parse_args()
    semilla = a.semilla if a.semilla is not None else random.randrange(1, 10**8)

    from PIL import Image
    os.makedirs(a.salida, exist_ok=True)
    plan = construir_plan(a.n, semilla)
    pipe, torch = cargar_modelo()

    with open(os.path.join(a.salida, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        tabla = csv.DictWriter(f, fieldnames=["archivo", "clase_esperada", "seed", "prompt"])
        tabla.writeheader()
        for item in plan:
            gen = torch.Generator("cpu").manual_seed(item["seed"])
            img = pipe(prompt=item["prompt"], num_inference_steps=PASOS, guidance_scale=GUIDANCE,
                       width=ANCHO, height=ALTO, generator=gen).images[0].convert("RGB")
            img.thumbnail((LADO_MAX, LADO_MAX), Image.LANCZOS)
            ruta = os.path.abspath(os.path.join(a.salida, item["archivo"]))
            img.save(ruta, "JPEG", quality=CALIDAD_JPG)
            tabla.writerow(item)
            f.flush()
            print(f"IMG {ruta}", flush=True)


if __name__ == "__main__":
    main()
