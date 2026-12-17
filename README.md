# Cats vs Dogs API

Clasificador de gatos y perros (MobileNetV2 + transfer learning) servido como **servicio de inferencia** con FastAPI y una app cliente en Streamlit.

```
Navegador → cats-vs-dogs-web (app_cliente.py, Streamlit) → HTTP POST /predecir → cats-vs-dogs-api (api.py, FastAPI + modelo) → JSON
```

## Qué trae este repositorio

```
cats-vs-dogs-api/
├── api.py                      servicio de inferencia con FastAPI (usa los .tflite)
├── catsdogs_core.py            contrato de inferencia: preparar la imagen, filtro e inferir()
├── requirements-api.txt        librerías de la API (sin TensorFlow)
├── app_cliente.py              app de Streamlit que le pide las predicciones a la API
├── requirements-cliente.txt    librerías de la app cliente
├── exportar_tflite.py          convierte el .keras a .tflite y genera models/
├── requirements.txt            librerías solo para exportar_tflite.py (TensorFlow)
├── render.yaml                 los dos servicios descritos como código (Blueprint de Render)
├── .streamlit/config.toml      tema de la app
├── notebooks/
│   └── entrenamiento_gatos_vs_perros.ipynb   notebook de Colab con el entrenamiento del modelo
└── models/
    ├── registro.json           versiones disponibles y cuál es la recomendada
    ├── contrato_inferencia.json
    ├── filtro/                 MobileNetV2 ImageNet (¿parece un gato o un perro?)
    └── v1/                     modelo.keras (original) · model.tflite · labels.txt · metadata.json
```

**¿Por qué TFLite?** Con TensorFlow completo la API ocupa cientos de MB de RAM y el plan gratuito de Render tiene 512 MB. El mismo modelo en `.tflite` se ejecuta con LiteRT y ocupa mucho menos.

## Endpoints de la API

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/` | Bienvenida y enlaces |
| GET | `/salud` | Estado del servicio y modelos cargados |
| GET | `/versiones` | Versiones disponibles |
| GET | `/contrato` | Qué recibe y qué devuelve el servicio |
| POST | `/predecir` | Recibe una imagen (`archivo`) y, opcional, `?version=v1`; devuelve la predicción en JSON |
| GET | `/docs` | Documentación interactiva (Swagger) |

Si la imagen no parece un gato ni un perro, `/predecir` devuelve `valido: false` con el motivo.

```json
{ "valido": true, "clase": "dog", "confianza": 0.97, "probabilidades": {"cat": 0.03, "dog": 0.97},
  "version": "v1", "tiempo_ms": 38.2, "archivo": "foto.jpg" }
```

## Correrlo en tu computador

```bash
pip install -r requirements-api.txt
uvicorn api:app --reload                       # http://127.0.0.1:8000/docs

pip install -r requirements-cliente.txt        # en otra terminal
streamlit run app_cliente.py
```

## Cómo se entrenó el modelo

El entrenamiento está en [`notebooks/entrenamiento_gatos_vs_perros.ipynb`](notebooks/entrenamiento_gatos_vs_perros.ipynb)
([abrir en Colab](https://colab.research.google.com/github/c-laverde/cats-vs-dogs-api/blob/main/notebooks/entrenamiento_gatos_vs_perros.ipynb)).
Se ejecutó en Colab con una GPU T4.

| | |
|---|---|
| **Dataset** | `cats_vs_dogs` de [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/cats_vs_dogs) (v4.0.1): 23.262 imágenes de gatos y perros, tras omitir 1.738 corruptas |
| **Partición** | 80 % entrenamiento · 10 % validación · 10 % prueba (2.326 imágenes: 1.160 gatos y 1.166 perros) |
| **Preparación** | Redimensionar a 224×224 y `mobilenet_v2.preprocess_input` (píxeles a [-1, 1]) |
| **Arquitectura** | MobileNetV2 preentrenada en ImageNet y **congelada** → `GlobalAveragePooling2D` → `Dropout(0,3)` → `Dense(1, sigmoide)`. Solo se entrenan 1.281 parámetros |
| **Aumento de datos** | Volteo horizontal y rotación aleatoria de ±10 % |
| **Entrenamiento** | Adam (lr 0,001), `binary_crossentropy`, lote de 32, hasta 8 épocas, precisión mixta `float16` |
| **Callbacks** | `ModelCheckpoint` (guarda la mejor época por exactitud de validación → `mejor_modelo.keras`), `EarlyStopping` (paciencia 3) y TensorBoard |
| **Resultado en prueba** | Exactitud 99,2 % · precisión, recall y F1 de 0,99 en ambas clases |

El filtro «¿parece un gato o un perro?» no se entrena: usa MobileNetV2 con los pesos de ImageNet tal cual.

## Generar o actualizar los modelos

Los `.tflite` salen del `.keras` (hace falta TensorFlow, solo para esto):

```bash
pip install -r requirements.txt
python exportar_tflite.py                                   # convierte models/v1/modelo.keras
python exportar_tflite.py --version v2 --keras otro.keras   # añade una versión nueva
```

## Publicar en Render

**New → Blueprint** con el `render.yaml` crea los dos servicios. Al crearlos, Render pide `API_URL` para la app: pega la URL de `cats-vs-dogs-api` (sin `/` al final). O a mano, un *Web Service* por cada uno:

| | API | App cliente |
|---|---|---|
| Build | `pip install -r requirements-api.txt` | `pip install -r requirements-cliente.txt` |
| Start | `uvicorn api:app --host 0.0.0.0 --port $PORT` | `streamlit run app_cliente.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
| Variables | `VERSION_MODELO` (opcional) | `API_URL` |

> En el plan gratuito, un servicio se duerme tras 15 minutos sin uso y tarda cerca de un minuto en despertar.

## Contrato de inferencia

| Paso | Detalle |
|---|---|
| Entrada | Imagen PNG, JPG, JPEG, BMP o WEBP de al menos 32 px por lado |
| Preparación | RGB → resize a 224×224 → píxeles a [-1, 1] (`x / 127.5 - 1`) |
| Filtro | MobileNetV2 ImageNet: si la probabilidad de perro/gato (clases 151–268 y 281–285) es < 0,3 → `valido: false` |
| Modelo | `.tflite`, una salida sigmoide = P(perro); `dog` si p > 0,5, si no `cat` |
| Salida | `valido`, `clase`, `confianza`, `probabilidades`, `version`, `tiempo_ms` |
