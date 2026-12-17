"""
catsdogs_core.py · Lógica compartida de Cats vs Dogs (sin interfaz)
-------------------------------------------------------------------
Contrato de inferencia (el mismo que tenía app.py antes de separar la lógica):
  entrada        → una imagen (PNG, JPG, JPEG, BMP o WEBP)
  procesamiento  → RGB · resize a 224×224 · píxeles a [-1, 1] (x / 127.5 - 1, igual que MobileNetV2.preprocess_input)
  filtro         → MobileNetV2 (ImageNet): ¿la imagen parece un gato o un perro?
                   Suma de clases ImageNet 151-268 (perros) y 281-285 (gatos). Si p < UMBRAL → valido=False
  modelo         → mejor_modelo.keras (MobileNetV2 + transfer learning), exportado a .tflite
                   y ejecutado con LiteRT: no necesita TensorFlow
  salida         → valido, clase, confianza, version (o el motivo del rechazo si no es gato/perro)
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

TAM = (224, 224)
EXTENSIONES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
MINIMO_PX = 32
UMBRAL = 0.3
# Rangos de clases ImageNet (fin exclusivo): perros 151-268 y gatos 281-285
RANGOS_ANIMAL = ((151, 269), (281, 286))
CLASES = ["cat", "dog"]  # el modelo da P(dog); P(cat) = 1 - P(dog)


class ModeloTFLite:
    """Envuelve un modelo .tflite para usarlo igual que uno de Keras: modelo.predict(x).
    LiteRT (ai-edge-litert) pesa unos pocos MB; TensorFlow completo ocupa cientos."""

    def __init__(self, ruta_tflite: str):
        from ai_edge_litert.interpreter import Interpreter
        self.interprete = Interpreter(model_path=ruta_tflite)
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]
        self.salida = self.interprete.get_output_details()[0]

    def predict(self, x, verbose=0):  # noqa: ARG002 · misma firma que Keras
        x = np.asarray(x, dtype=np.float32)
        filas = []
        for i in range(len(x)):  # el modelo .tflite recibe una imagen a la vez
            self.interprete.set_tensor(self.entrada["index"], x[i:i + 1])
            self.interprete.invoke()
            filas.append(self.interprete.get_tensor(self.salida["index"])[0].copy())
        return np.stack(filas)


def cargar_modelo_tflite(ruta_tflite: str) -> ModeloTFLite:
    return ModeloTFLite(ruta_tflite)


def abrir_imagen(entrada) -> Image.Image:
    if isinstance(entrada, Image.Image):
        return entrada
    if isinstance(entrada, (bytes, bytearray)):
        return Image.open(io.BytesIO(entrada))
    return Image.open(entrada)


def preparar(imagen: Image.Image) -> np.ndarray:
    imagen = imagen.convert("RGB").resize(TAM)
    return (np.asarray(imagen, dtype=np.float32) / 127.5) - 1.0


def p_animal(probs_imagenet: np.ndarray) -> float:
    return float(sum(probs_imagenet[a:b].sum() for a, b in RANGOS_ANIMAL))


def inferir(modelo, filtro, nombres_imagenet: list[str], entrada, version: str) -> dict:
    """Función de inferencia reutilizable: filtro ImageNet → modelo gato/perro."""
    imagen = abrir_imagen(entrada)
    if min(imagen.size) < MINIMO_PX:
        raise ValueError(f"La imagen es demasiado pequeña (mínimo {MINIMO_PX} px por lado).")
    t0 = time.perf_counter()
    x = preparar(imagen)[np.newaxis]

    # 1. Filtro: ¿parece gato o perro?
    probs = filtro.predict(x)[0].astype("float32")
    pa = p_animal(probs)
    if pa < UMBRAL:
        parece = nombres_imagenet[int(np.argmax(probs))] if nombres_imagenet else None
        return {"valido": False, "error": "La imagen no parece un gato ni un perro",
                "parece": parece, "p_animal": round(pa, 3), "version": version,
                "tiempo_ms": round((time.perf_counter() - t0) * 1000, 1)}

    # 2. Modelo entrenado
    p = float(modelo.predict(x)[0][0])
    return {"valido": True, "clase": "dog" if p > 0.5 else "cat",
            "confianza": round(max(p, 1 - p), 4),
            "probabilidades": {"cat": round(1 - p, 4), "dog": round(p, 4)},
            "version": version, "tiempo_ms": round((time.perf_counter() - t0) * 1000, 1)}


# --------------------------------------------------------------------- registro de versiones
def descubrir_versiones(raiz: str | os.PathLike = ".") -> dict:
    """Lee models/registro.json. Si no existe, busca carpetas models/v*/ con un model.tflite."""
    raiz = Path(raiz)
    carpeta = raiz / "models"
    registro = {"recomendada": None, "versiones": {}}
    archivo = carpeta / "registro.json"
    if archivo.exists():
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        registro["recomendada"] = datos.get("recomendada")
        for v in datos.get("versiones", []):
            ruta = carpeta / v["version"]
            if (ruta / "model.tflite").exists():
                registro["versiones"][v["version"]] = {**v, "ruta": str(ruta)}
    if carpeta.exists():
        for ruta in sorted(p for p in carpeta.iterdir() if p.is_dir() and p.name.startswith("v")):
            if ruta.name not in registro["versiones"] and (ruta / "model.tflite").exists():
                meta = ruta / "metadata.json"
                info = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
                registro["versiones"][ruta.name] = {"version": ruta.name, **info, "ruta": str(ruta)}
    if registro["recomendada"] not in registro["versiones"] and registro["versiones"]:
        registro["recomendada"] = next(iter(registro["versiones"]))
    return registro
