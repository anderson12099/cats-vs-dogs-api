"""
app_cliente.py · Clasificador de adopción (cliente)
---------------------------------------------------
Una app de Streamlit que NO carga el modelo: le envía cada imagen a la API (api.py)
por HTTP y muestra lo que la API responde. Si la imagen es un perro o un gato,
muestra junto a ella un formulario de adopción (por ahora solo visual).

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

st.set_page_config(page_title="Clasificador de adopción", page_icon="🐾", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ESPERA = 90  # segundos. En el plan gratuito, una API dormida tarda hasta ~1 minuto en despertar.
UMBRAL_DUDA = 0.60
ANCHO_IMAGEN = 260  # píxeles: tamaño de la vista previa de cada imagen
NOMBRES = {"cat": "Gato 🐱", "dog": "Perro 🐶"}
ANIMAL = {"cat": "gato", "dog": "perro"}
COLOR_LEIDA, COLOR_OTRA = "#2F5D8A", "#B8C4CF"


class ErrorApi(Exception):
    """Fallo al consultar la API. Al ser una excepción, el resultado no se guarda en caché."""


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


@st.cache_data(show_spinner=False, max_entries=50)
def predecir(nombre: str, contenido: bytes, tipo: str, version: str):
    """POST /predecir. Se guarda en caché para no volver a llamar a la API cada vez que se
    interactúa con un formulario (Streamlit vuelve a ejecutar la página en cada interacción)."""
    t0 = time.perf_counter()
    try:
        respuesta = requests.post(f"{API_URL}/predecir", params={"version": version},
                                  files={"archivo": (nombre, contenido, tipo)}, timeout=ESPERA)
    except requests.exceptions.Timeout:
        raise ErrorApi(("timeout", None))
    except requests.exceptions.RequestException as e:
        raise ErrorApi(("red", str(e)))
    ms = (time.perf_counter() - t0) * 1000
    if respuesta.status_code != 200:
        detalle = respuesta.json().get("detail") if "json" in respuesta.headers.get("content-type", "") else respuesta.text
        raise ErrorApi((respuesta.status_code, detalle))
    return respuesta.json(), respuesta.status_code, ms


def grafico(probabilidades: dict, clase: str):
    df = pd.DataFrame({"Clase": [NOMBRES.get(c, c) for c in probabilidades], "p": list(probabilidades.values()),
                       "leida": [c == clase for c in probabilidades]})
    df["texto"] = df["p"].map(pct)
    base = alt.Chart(df).encode(y=alt.Y("Clase:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)))
    barras = base.mark_bar(height=14).encode(x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
                                             color=alt.condition("datum.leida", alt.value(COLOR_LEIDA), alt.value(COLOR_OTRA)))
    texto = base.mark_text(align="left", dx=6, fontSize=13).encode(x="p:Q", text="texto:N")
    return (barras + texto).properties(height=90).configure_view(stroke=None)


def formulario_adopcion(clave: str, animal: str):
    """Formulario de muestra: por ahora los datos NO se envían ni se guardan en ningún lado."""
    st.markdown(f"**Ficha de adopción del {animal}**")
    with st.form(f"form_{clave}", clear_on_submit=False):
        c1, c2 = st.columns([3, 2])
        c1.text_input("Nombre", placeholder=f"Nombre del {animal}")
        c2.number_input("Edad (años)", min_value=0, max_value=30, value=1, step=1)
        st.text_input("Raza", placeholder="Ej.: Criollo, Labrador, Siamés…")
        st.text_area("Motivo de adopción", placeholder=f"Cuéntanos por qué este {animal} busca un hogar…", height=90)
        enviado = st.form_submit_button("Enviar solicitud")
    if enviado:
        st.info("Esto es solo una vista previa del formulario: no se envió ningún dato.")


# --------------------------------------------------------------------------- modo técnico
# Apagado: la app muestra solo lo que necesita quien la usa.
# Encendido: aparecen la URL de la API, el flujo, la versión del modelo, los tiempos y el JSON.
# También se puede abrir encendido con ?tecnico=1 al final de la URL de la app.
with st.sidebar:
    tecnico = st.toggle("Modo técnico", value=st.query_params.get("tecnico") == "1",
                        help="Muestra cómo la app habla con la API: URL, versión del modelo, tiempos y respuesta JSON.")

st.title("Clasificador de adopción")
st.write("Esta app no tiene el modelo: envía tus imágenes a un **servicio de inferencia** en internet y muestra lo que responde. "
         "Si la imagen es un perro o un gato, aparece su ficha de adopción."
         if tecnico else
         "Sube las fotos de los perros y gatos que buscan hogar. La IA identifica si es un **perro** o un **gato** "
         "y, en ese caso, puedes completar su ficha de adopción.")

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

# --------------------------------------------------------------------------- imágenes
archivos = st.file_uploader("Fotos de perros o gatos (PNG, JPG, JPEG, BMP o WEBP). Puedes subir varias.",
                            type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True)
if not archivos:
    st.info("Sube una o más imágenes para enviarlas a la API." if tecnico else "Sube una o más fotos para empezar.")
    st.stop()

# Cada imagen tiene su propia fila: la foto a la izquierda y, a su lado, el resultado y la ficha de adopción.
for i, archivo in enumerate(archivos):
    st.divider()
    izq, der = st.columns([2, 5], gap="large")
    with izq:
        st.image(archivo, caption=archivo.name, width=ANCHO_IMAGEN)

    with der:
        try:
            with st.spinner("Enviando la imagen a la API…" if tecnico else "Analizando la imagen…"):
                r, codigo, ida_y_vuelta = predecir(archivo.name, archivo.getvalue(), archivo.type or "image/jpeg", version)
        except ErrorApi as e:
            tipo_error, detalle = e.args[0]
            if tipo_error == "timeout":
                st.error(f"La API no respondió en {ESPERA} segundos. Intenta de nuevo: quizá se estaba despertando."
                         if tecnico else "El servicio tardó demasiado en responder. Intenta de nuevo.")
            elif tipo_error == "red":
                st.error(f"No se pudo hablar con la API: {detalle}" if tecnico
                         else "No se pudo analizar la imagen. Intenta de nuevo.")
            else:
                st.error(f"La API respondió con el código {tipo_error}: {detalle}" if tecnico
                         else f"No se pudo analizar la imagen: {detalle}" if tipo_error < 500
                         else "El servicio tuvo un problema al analizar la imagen. Intenta de nuevo más tarde.")
            continue

        if not r["valido"]:
            st.warning("Esta imagen no parece un perro ni un gato, así que no se puede registrar para adopción. "
                       "Prueba con otra foto.")
            if tecnico and r.get("parece"):
                st.caption(f"El filtro vio: «{r['parece']}» (probabilidad de animal: {pct(r['p_animal'])}).")
        else:
            col_res, col_form = st.columns(2, gap="large")
            with col_res:
                st.caption(f"Resultado · modelo {r['version']}" if tecnico else "Resultado")
                st.subheader(NOMBRES.get(r["clase"], r["clase"]))
                st.write(f"Confianza: {pct(r['confianza'])}")
                if r["confianza"] < UMBRAL_DUDA:
                    st.warning(f"Confianza menor a {pct(UMBRAL_DUDA)}: el modelo tiene dudas.")
                st.altair_chart(grafico(r["probabilidades"], r["clase"]), theme=None, width="stretch")
            with col_form:
                formulario_adopcion(f"{i}_{archivo.name}", ANIMAL[r["clase"]])

        if tecnico:
            c1, c2, c3 = st.columns(3)
            c1.metric("Código HTTP", codigo)
            c2.metric("Modelo", f"{r['tiempo_ms']:.0f} ms")
            c3.metric("Ida y vuelta", f"{ida_y_vuelta:.0f} ms", help="Lo que tardó todo: subir la imagen por internet, "
                      "que la API la lea y que vuelva la respuesta. La diferencia con el tiempo del modelo es la red.")
            with st.expander("Respuesta de la API en JSON"):
                st.json(r)
