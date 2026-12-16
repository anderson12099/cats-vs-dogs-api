import io
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image

app = FastAPI(title="Cats vs Dogs API", version="1.0")

modelo = tf.keras.models.load_model("mejor_modelo.keras")
filtro = tf.keras.applications.MobileNetV2(weights="imagenet")
pre = tf.keras.applications.mobilenet_v2.preprocess_input
UMBRAL = 0.3

PAGINA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gatos vs Perros</title>
<style>
body{font-family:system-ui,sans-serif;max-width:480px;margin:2rem auto;padding:0 1rem;text-align:center}
img{max-width:100%;border-radius:8px;margin:1rem 0}
button{padding:.6rem 1.2rem;font-size:1rem;cursor:pointer}
#res{font-size:1.2rem;margin-top:1rem}
</style></head><body>
<h1>🐱 Gatos vs Perros 🐶</h1>
<p>Sube una foto y el modelo dirá si es un gato o un perro.</p>
<input type="file" id="f" accept="image/*"><br>
<img id="vista" style="display:none">
<button onclick="enviar()">Clasificar</button>
<div id="res"></div>
<p><a href="/docs">Documentación de la API</a></p>
<script>
const f=document.getElementById('f'),vista=document.getElementById('vista'),res=document.getElementById('res');
f.onchange=()=>{if(f.files[0]){vista.src=URL.createObjectURL(f.files[0]);vista.style.display='block';res.textContent='';}};
async function enviar(){
  if(!f.files[0]){res.textContent='Elige una imagen primero';return;}
  res.textContent='Analizando... (la primera vez puede tardar hasta 1 minuto)';
  const fd=new FormData();fd.append('file',f.files[0]);
  try{
    const r=await fetch('/predict',{method:'POST',body:fd});
    const d=await r.json();
    if(!r.ok){res.textContent='Error: '+d.detail;return;}
    if(!d.valido){res.textContent='⚠️ '+d.error+' (parece: '+d.parece+')';return;}
    const n=d.clase==='dog'?'Perro 🐶':'Gato 🐱';
    res.textContent=n+' — confianza '+(d.confianza*100).toFixed(1)+'%';
  }catch(e){res.textContent='No se pudo conectar con el servicio';}
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def inicio():
    return PAGINA


@app.get("/salud")
def salud():
    return {"status": "ok", "modelo_cargado": True, "clases": ["cat", "dog"]}


@app.get("/contrato")
def contrato():
    return {
        "entrada": "POST /predict con un archivo de imagen en el campo 'file'",
        "pasos": [
            "Redimensionar a 224x224 y convertir a RGB",
            "Normalizar con preprocess_input de MobileNetV2",
            "Filtro: si no parece gato ni perro, devuelve valido=false",
            "Modelo entrenado: sigmoid > 0.5 es dog, de lo contrario cat",
        ],
        "salida_valida": {"valido": True, "clase": "cat | dog", "confianza": "0 a 1"},
        "salida_rechazada": {"valido": False, "error": "texto", "parece": "objeto detectado", "p_animal": "0 a 1"},
        "umbral_filtro": UMBRAL,
    }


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