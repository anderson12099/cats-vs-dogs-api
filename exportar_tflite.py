"""
exportar_tflite.py · Convierte los modelos de Keras a .tflite y arma la carpeta models/
-----------------------------------------------------------------------------------------
Equivalente al notebook "Clase9_Exportar_TFLite" de RadioLab. Se corre una sola vez (o cuando
reentrenes el modelo) en un computador con TensorFlow; la API en producción NO necesita TensorFlow.

    pip install -r requirements.txt
    python exportar_tflite.py                      # usa models/v1/modelo.keras
    python exportar_tflite.py --version v2 --keras ruta/a/otro_modelo.keras --descripcion "Reentrenado"

Genera
  models/vN/model.tflite      el clasificador gato/perro
  models/vN/labels.txt        orden de las clases
  models/vN/metadata.json     huella (md5) del modelo, entrada y fecha
  models/filtro/model.tflite  MobileNetV2 ImageNet (filtro "¿parece gato o perro?")
  models/filtro/imagenet_clases.json
  models/registro.json y models/contrato_inferencia.json
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

RAIZ = Path(__file__).parent
MODELS = RAIZ / "models"


def a_float32(modelo: tf.keras.Model) -> tf.keras.Model:
    """Si el modelo se entrenó con precisión mixta (mixed_float16), TFLite no lo convierte:
    se reconstruye idéntico en float32 y se copian los pesos."""
    def cambiar(nodo):
        if isinstance(nodo, dict):
            if nodo.get("class_name") == "DTypePolicy" or nodo.get("name") == "mixed_float16":
                nodo = {**nodo, "name": "float32"}
            return {k: cambiar(v) for k, v in nodo.items()}
        if isinstance(nodo, list):
            return [cambiar(v) for v in nodo]
        return nodo

    config = cambiar(modelo.get_config())
    nuevo = type(modelo).from_config(config)
    nuevo.build(modelo.input_shape)
    nuevo.set_weights(modelo.get_weights())
    return nuevo


def a_tflite(modelo: tf.keras.Model, destino: Path) -> None:
    conversor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(conversor.convert())
    print(f"  {destino.relative_to(RAIZ)}  ({destino.stat().st_size / 1e6:.1f} MB)")


def comprobar(modelo: tf.keras.Model, ruta_tflite: Path) -> float:
    """Misma imagen aleatoria por Keras y por TFLite: devuelve la diferencia máxima."""
    x = np.random.default_rng(0).uniform(-1, 1, (1, 224, 224, 3)).astype("float32")
    interprete = tf.lite.Interpreter(model_path=str(ruta_tflite))
    interprete.allocate_tensors()
    interprete.set_tensor(interprete.get_input_details()[0]["index"], x)
    interprete.invoke()
    lite = interprete.get_tensor(interprete.get_output_details()[0]["index"])
    return float(np.abs(lite - modelo.predict(x, verbose=0)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--keras", default=None, help="ruta del .keras (por defecto models/<version>/modelo.keras)")
    ap.add_argument("--descripcion", default="MobileNetV2 + transfer learning (gatos vs perros)")
    args = ap.parse_args()

    ruta_keras = Path(args.keras) if args.keras else MODELS / args.version / "modelo.keras"
    carpeta = MODELS / args.version
    print("Convirtiendo…")

    modelo = a_float32(tf.keras.models.load_model(ruta_keras, compile=False))
    a_tflite(modelo, carpeta / "model.tflite")
    dif = comprobar(modelo, carpeta / "model.tflite")
    print(f"  diferencia máxima Keras vs TFLite: {dif:.2e}")
    (carpeta / "labels.txt").write_text("0 cat\n1 dog\n", encoding="utf-8")
    (carpeta / "metadata.json").write_text(json.dumps({
        "version": args.version, "fecha": datetime.now().isoformat(timespec="seconds"),
        "descripcion": args.descripcion, "clases": ["cat", "dog"],
        "salida": "una sola neurona sigmoide = P(dog)", "entrada": [224, 224, 3],
        "md5_modelo": hashlib.md5(ruta_keras.read_bytes()).hexdigest(),
        "tensorflow": tf.__version__,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Filtro: MobileNetV2 con pesos de ImageNet (1000 clases)
    filtro = tf.keras.applications.MobileNetV2(weights="imagenet")
    a_tflite(filtro, MODELS / "filtro" / "model.tflite")
    indice = tf.keras.utils.get_file(
        "imagenet_class_index.json",
        "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json")
    datos = json.loads(Path(indice).read_text(encoding="utf-8"))
    nombres = [datos[str(i)][1] for i in range(1000)]
    (MODELS / "filtro" / "imagenet_clases.json").write_text(json.dumps(nombres), encoding="utf-8")

    # Registro de versiones (se conservan las que ya estaban)
    archivo = MODELS / "registro.json"
    registro = json.loads(archivo.read_text(encoding="utf-8")) if archivo.exists() else {"recomendada": args.version, "versiones": []}
    registro["proyecto"] = "cats-vs-dogs-api"
    registro["clases"] = ["cat", "dog"]
    registro["versiones"] = [v for v in registro["versiones"] if v["version"] != args.version]
    registro["versiones"].append({"version": args.version, "descripcion": args.descripcion,
                                  "fecha": datetime.now().isoformat(timespec="seconds")})
    registro["versiones"].sort(key=lambda v: v["version"])
    archivo.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")

    (MODELS / "contrato_inferencia.json").write_text(json.dumps({
        "entrada": {"tipo": "imagen", "formatos": [".png", ".jpg", ".jpeg", ".bmp", ".webp"],
                    "minimo_px": 32, "modo": "cualquiera (se convierte a RGB)"},
        "procesamiento": {"modo_color": "RGB", "redimension": "Image.resize", "tamano": [224, 224],
                          "normalizacion": "x / 127.5 - 1  →  [-1, 1] (MobileNetV2.preprocess_input)"},
        "filtro": {"modelo": "MobileNetV2 ImageNet", "clases_animal": "151-268 (perros) y 281-285 (gatos)",
                   "umbral": 0.3, "si_no_pasa": {"valido": False, "error": "str", "parece": "str", "p_animal": "float"}},
        "modelo": {"formato": ".tflite (LiteRT)", "salidas": 1, "activacion_final": "sigmoid = P(dog)",
                   "clase": "dog si p > 0.5, si no cat"},
        "salida": {"valido": "bool", "clase": "cat | dog", "confianza": "float 0.5-1",
                   "probabilidades": {"cat": "float", "dog": "float"}, "version": "str", "tiempo_ms": "float"},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Listo: carpeta models/ generada.")


if __name__ == "__main__":
    main()
