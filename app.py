import io
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

app = FastAPI(title="Cats vs Dogs API")

modelo = tf.keras.models.load_model("mejor_modelo.keras")
filtro = tf.keras.applications.MobileNetV2(weights="imagenet")
pre = tf.keras.applications.mobilenet_v2.preprocess_input
UMBRAL = 0.3


@app.get("/")
def salud():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB").resize((224, 224))
    except Exception:
        raise HTTPException(400, "No se pudo leer la imagen")

    x = pre(np.array(img, dtype="float32")[None])

    # 1. Filtro: ¿parece gato o perro?
    probs = filtro.predict(x, verbose=0)[0].astype("float32")
    p_animal = float(probs[151:269].sum() + probs[281:286].sum())
    if p_animal < UMBRAL:
        top = tf.keras.applications.mobilenet_v2.decode_predictions(probs[None], top=1)[0][0]
        return {"valido": False,
                "error": "La imagen no parece un gato ni un perro",
                "parece": top[1],
                "p_animal": round(p_animal, 3)}

    # 2. Modelo entrenado
    p = float(modelo.predict(x, verbose=0)[0][0])
    return {"valido": True,
            "clase": "dog" if p > 0.5 else "cat",
            "confianza": round(max(p, 1 - p), 4)}