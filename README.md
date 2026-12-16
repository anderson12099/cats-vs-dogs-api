# Cats vs Dogs API

Clasificador de gatos y perros (MobileNetV2 + transfer learning) servido con FastAPI.

- `GET /` estado del servicio
- `POST /predict` recibe una imagen (`file`) y devuelve la clase y la confianza.
  Si la imagen no parece un gato ni un perro, devuelve `valido: false`.

Documentación interactiva en `/docs`.