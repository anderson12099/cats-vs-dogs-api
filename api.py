"""
api.py · Servicio de inferencia de Cats vs Dogs
-----------------------------------------------
API de FastAPI lista para vivir en internet como servicio web (Render).

Endpoints
  GET  /            → bienvenida y enlaces útiles
  GET  /salud       → ¿el servicio está vivo y el modelo cargado?
  GET  /versiones   → versiones disponibles y cuál es la recomendada
  GET  /contrato    → qué recibe y qué devuelve el servicio
  POST /predecir    → recibe una imagen (campo `archivo`) y devuelve la predicción (JSON)
  GET  /docs        → documentación interactiva (Swagger), la genera FastAPI

Usa modelos .tflite (models/v1/model.tflite y models/filtro/model.tflite) con LiteRT:
no necesita TensorFlow, así que cabe en el plan gratuito de Render (512 MB).

Variables de entorno (se configuran en Render → Environment)
  VERSION_MODELO   versión que se usa si la petición no pide otra (por defecto, la recomendada)

Correrla en tu computador:  uvicorn api:app --reload   →  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

import catsdogs_core as cd

RAIZ = Path(__file__).parent
REGISTRO = cd.descubrir_versiones(RAIZ)
VERSIONES = REGISTRO["versiones"]
VERSION_POR_DEFECTO = os.getenv("VERSION_MODELO") or REGISTRO["recomendada"]
INICIO = time.time()

# Los modelos se cargan una sola vez y se guardan en memoria (caché).
_modelos: dict[str, object] = {}
_filtro: dict[str, object] = {}


def obtener_filtro():
    """Filtro MobileNetV2 (ImageNet) + nombres de clase, compartido por todas las versiones."""
    if not _filtro:
        carpeta = RAIZ / "models" / "filtro"
        ruta = carpeta / "model.tflite"
        if not ruta.exists():
            raise HTTPException(status_code=500, detail=f"Falta {ruta.relative_to(RAIZ)}. Genéralo con exportar_tflite.py.")
        _filtro["modelo"] = cd.cargar_modelo_tflite(str(ruta))
        nombres = carpeta / "imagenet_clases.json"
        _filtro["nombres"] = json.loads(nombres.read_text(encoding="utf-8")) if nombres.exists() else []
    return _filtro["modelo"], _filtro["nombres"]


def obtener_modelo(version: str):
    if version not in VERSIONES:
        raise HTTPException(status_code=404,
                            detail=f"La versión '{version}' no existe. Disponibles: {sorted(VERSIONES)}")
    if version not in _modelos:
        ruta = Path(VERSIONES[version]["ruta"]) / "model.tflite"
        if not ruta.exists():
            raise HTTPException(status_code=500, detail=f"Falta {ruta.relative_to(RAIZ)}. Genéralo con exportar_tflite.py.")
        _modelos[version] = cd.cargar_modelo_tflite(str(ruta))
    return _modelos[version]


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Al arrancar carga el filtro y la versión por defecto, para que la primera predicción sea rápida."""
    obtener_filtro()
    if VERSION_POR_DEFECTO:
        obtener_modelo(VERSION_POR_DEFECTO)
    yield


app = FastAPI(
    lifespan=ciclo_de_vida,
    title="Cats vs Dogs · servicio de inferencia",
    version="2.0",
    description="Clasifica una imagen como gato (`cat`) o perro (`dog`). "
                "Si la imagen no parece ni un gato ni un perro, devuelve `valido: false`.",
)

# CORS: permite que una página web de otro dominio (por ejemplo, tu app) llame a esta API.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def inicio():
    return {"servicio": "Cats vs Dogs", "estado": "activo", "documentacion": "/docs",
            "endpoints": ["/salud", "/versiones", "/contrato", "/predecir"]}


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelos_en_memoria": sorted(_modelos),
            "version_por_defecto": VERSION_POR_DEFECTO,
            "segundos_encendido": round(time.time() - INICIO)}


@app.get("/versiones")
def versiones():
    detalle = [{"version": v, "descripcion": info.get("descripcion")} for v, info in VERSIONES.items()]
    return {"recomendada": REGISTRO["recomendada"], "por_defecto": VERSION_POR_DEFECTO, "versiones": detalle}


@app.get("/contrato")
def contrato():
    archivo = RAIZ / "models" / "contrato_inferencia.json"
    if archivo.exists():
        return json.loads(archivo.read_text(encoding="utf-8"))
    return {"entrada": "imagen PNG/JPG", "salida": ["valido", "clase", "confianza", "version"]}


@app.post("/predecir")
async def predecir(archivo: UploadFile = File(..., description="Imagen en PNG, JPG, JPEG, BMP o WEBP"),
                   version: str | None = Query(None, description="v1, v2… Si no la envías, se usa la versión por defecto")):
    if not (archivo.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    version = version or VERSION_POR_DEFECTO
    modelo = obtener_modelo(version)
    filtro, nombres = obtener_filtro()
    contenido = await archivo.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo llegó vacío.")
    try:
        resultado = cd.inferir(modelo, filtro, nombres, contenido, version)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="No se pudo leer la imagen. Envía un PNG o JPG.")
    resultado["archivo"] = archivo.filename
    return resultado
