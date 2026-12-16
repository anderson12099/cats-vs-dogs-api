"""
app_cliente.py · Cats vs Dogs cliente
-------------------------------------
Una app de Streamlit que NO carga el modelo: le envía la imagen a la API (api.py)
por HTTP y muestra lo que la API responde. Es la arquitectura "frontend + servicio":

    Navegador → app_cliente.py (Streamlit) → HTTP POST /predecir → api.py (FastAPI + modelo) → JSON

Variable de entorno (Render → Environment)
  API_URL   dirección de tu API, por ejemplo https://cats-vs-dogs-api-xxxx.onrender.com  (sin "/" al final)
"""

import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Cats vs Dogs", page_icon="🐾", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ESPERA = 90  # segundos. En el plan gratuito, una API dormida tarda hasta ~1 minuto en despertar.
UMBRAL_DUDA = 0.60
NOMBRES = {"cat": "Gato 🐱", "dog": "Perro 🐶"}
COLOR_LEIDA, COLOR_OTRA = "#2F5D8A", "#B8C4CF"


def pct(v):
    return f"{v * 100:.0f} %"


@st.cache_data(ttl=60, show_spinner=False)
def consultar(ruta: str):
    """GET a la API. Devuelve (datos, error)."""
    try:
        r = requests.get(f"{API_URL}{ruta}", timeout=ESPERA)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.RequestException as e:
        return None, str(e)


def grafico(probabilidades: dict, clase: str):
    df = pd.DataFrame({"Clase": [NOMBRES.get(c, c) for c in probabilidades], "p": list(probabilidades.values()),
                       "leida": [c == clase for c in probabilidades]})
    df["texto"] = df["p"].map(pct)
    base = alt.Chart(df).encode(y=alt.Y("Clase:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)))
    barras = base.mark_bar(height=14).encode(x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
                                             color=alt.condition("datum.leida", alt.value(COLOR_LEIDA), alt.value(COLOR_OTRA)))
    texto = base.mark_text(align="left", dx=6, fontSize=13).encode(x="p:Q", text="texto:N")
    return (barras + texto).properties(height=100).configure_view(stroke=None)


# --------------------------------------------------------------------------- modo técnico
# Apagado: la app muestra solo lo que necesita quien la usa.
# Encendido: aparecen la URL de la API, el flujo, la versión del modelo, los tiempos y el JSON.
# También se puede abrir encendido con ?tecnico=1 al final de la URL de la app.
with st.sidebar:
    tecnico = st.toggle("Modo técnico", value=st.query_params.get("tecnico") == "1",
                        help="Muestra cómo la app habla con la API: URL, versión del modelo, tiempos y respuesta JSON.")

st.title("Cats vs Dogs · cliente" if tecnico else "Cats vs Dogs")
st.write("Esta app no tiene el modelo: envía tu imagen a un **servicio de inferencia** en internet y muestra lo que responde."
         if tecnico else "Sube la foto de un gato o un perro y la IA te dice cuál es.")

# --------------------------------------------------------------------------- barra lateral: estado de la API
with st.sidebar:
    if tecnico:
        st.subheader("Servicio de inferencia")
        st.code(API_URL, language=None)
    with st.spinner("Conectando… la primera vez puede tardar hasta un minuto."):
        salud, error = consultar("/salud")
    if error:
        if tecnico:
            st.error("No hay conexión con la API.")
            st.caption(f"Detalle: {error}")
            st.markdown("Revisa que la variable de entorno **API_URL** tenga la dirección de tu API "
                        "y que el servicio esté activo en Render.")
        else:
            st.error("El servicio no está disponible en este momento. Intenta de nuevo en un minuto.")
        if st.button("Reintentar"):
            st.cache_data.clear()
            st.rerun()
        st.stop()
    datos_versiones, _ = consultar("/versiones")
    opciones = [v["version"] for v in (datos_versiones or {}).get("versiones", [])] or ["v1"]
    por_defecto = (datos_versiones or {}).get("por_defecto") or opciones[0]
    version = por_defecto if por_defecto in opciones else opciones[0]
    if tecnico:
        st.success("API conectada")
        version = st.radio("Versión del modelo", opciones, index=opciones.index(version),
                           format_func=lambda v: f"{v} (por defecto)" if v == por_defecto else v)
        st.markdown(f"[Abrir la documentación de la API]({API_URL}/docs)")
        st.code(f"Tú → esta app\n→ POST {API_URL.split('//')[-1]}/predecir\n→ modelo {version}\n→ JSON → esta app", language=None)
    else:
        st.success("Servicio listo")

# --------------------------------------------------------------------------- lectura
archivo = st.file_uploader("Imagen de un gato o un perro (PNG o JPG)", type=["png", "jpg", "jpeg", "bmp", "webp"])
if archivo is None:
    st.info("Sube una imagen para enviarla a la API." if tecnico else "Sube una imagen para analizarla.")
    st.stop()

izq, der = st.columns([5, 4], gap="large")
with izq:
    st.image(archivo, caption=archivo.name, width="stretch")

with der:
    t0 = time.perf_counter()
    with st.spinner("Enviando la imagen a la API…" if tecnico else "Analizando la imagen…"):
        try:
            respuesta = requests.post(f"{API_URL}/predecir", params={"version": version},
                                      files={"archivo": (archivo.name, archivo.getvalue(), archivo.type)},
                                      timeout=ESPERA)
        except requests.exceptions.Timeout:
            st.error(f"La API no respondió en {ESPERA} segundos. Intenta de nuevo: quizá se estaba despertando."
                     if tecnico else "El servicio tardó demasiado en responder. Intenta de nuevo.")
            st.stop()
        except requests.exceptions.RequestException as e:
            st.error(f"No se pudo hablar con la API: {e}" if tecnico else "No se pudo analizar la imagen. Intenta de nuevo.")
            st.stop()
    ida_y_vuelta = (time.perf_counter() - t0) * 1000

    if respuesta.status_code != 200:
        detalle = respuesta.json().get("detail") if "json" in respuesta.headers.get("content-type", "") else respuesta.text
        st.error(f"La API respondió con el código {respuesta.status_code}: {detalle}" if tecnico
                 else f"No se pudo analizar la imagen: {detalle}" if respuesta.status_code < 500
                 else "El servicio tuvo un problema al analizar la imagen. Intenta de nuevo más tarde.")
        st.stop()

    r = respuesta.json()
    if not r["valido"]:
        st.warning(f"{r['error']}." + (f" Parece: **{r['parece']}** (p. animal {pct(r['p_animal'])})." if r.get("parece") else ""))
    else:
        st.caption(f"La API leyó con la versión {r['version']}" if tecnico else "Resultado")
        st.header(NOMBRES.get(r["clase"], r["clase"]))
        st.write(f"Confianza: {pct(r['confianza'])}")
        if r["confianza"] < UMBRAL_DUDA:
            st.warning(f"Confianza menor a {pct(UMBRAL_DUDA)}: el modelo duda.")
        st.altair_chart(grafico(r["probabilidades"], r["clase"]), theme=None, width="stretch")

    if tecnico:
        c1, c2, c3 = st.columns(3)
        c1.metric("Código HTTP", respuesta.status_code)
        c2.metric("Modelo", f"{r['tiempo_ms']:.0f} ms")
        c3.metric("Ida y vuelta", f"{ida_y_vuelta:.0f} ms", help="Lo que tardó todo: subir la imagen por internet, "
                  "que la API la lea y que vuelva la respuesta. La diferencia con el tiempo del modelo es la red.")
        with st.expander("Respuesta de la API en JSON"):
            st.json(r)

# --------------------------------------------------------------------------- formulario de adopción (solo visual)
# Aparece únicamente si la imagen se clasificó como gato o perro (valido = True).
# Por ahora no tiene funcionalidad: los datos NO se envían ni se guardan en ningún lado.
if r["valido"]:
    animal = "gato" if r["clase"] == "cat" else "perro"
    st.divider()
    st.subheader(f"Registrar a este {animal} para adopción")
    st.caption("Formulario de muestra: por ahora los datos no se envían ni se guardan en ningún lado.")
    with st.form("form_adopcion", clear_on_submit=False):
        c1, c2 = st.columns(2)
        nombre = c1.text_input("Nombre", placeholder=f"Nombre del {animal}")
        edad = c2.number_input("Edad (años)", min_value=0, max_value=30, value=1, step=1)
        raza = st.text_input("Raza", placeholder="Ej.: Criollo, Labrador, Siamés…")
        motivo = st.text_area("Motivo de adopción", placeholder=f"Cuéntanos por qué este {animal} busca un hogar…", height=110)
        enviado = st.form_submit_button("Enviar solicitud")
    if enviado:
        st.info("Esto es solo una vista previa del formulario: no se envió ningún dato.")
