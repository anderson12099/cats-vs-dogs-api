"""
app_cliente.py · Clasificador de adopción (cliente)
---------------------------------------------------
Una app de Streamlit que NO carga el modelo: le envía cada imagen a la API (api.py)
por HTTP y muestra lo que la API responde. Si la imagen es un perro o un gato,
muestra junto a ella un formulario de adopción (por ahora solo visual).

    Navegador → app_cliente.py (Streamlit) → HTTP POST /predecir → api.py (FastAPI + modelo) → JSON

Variable de entorno (Render → Environment)
  API_URL   dirección de tu API, por ejemplo https://cats-vs-dogs-api-xxxx.onrender.com  (sin "/" al final)

Diseño: el color identifica a la especie (perro = ámbar, gato = violeta). Para cambiar la paleta,
edita las constantes de la sección "paleta".
"""

import os
import time

import requests
import streamlit as st

st.set_page_config(page_title="Clasificador de adopción", page_icon="🐾", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ESPERA = 90  # segundos. En el plan gratuito, una API dormida tarda hasta ~1 minuto en despertar.
ANIMAL = {"cat": "gato", "dog": "perro"}
EMOJI = {"cat": "🐱", "dog": "🐶"}

# --------------------------------------------------------------------------- paleta
TINTA, TENUE, PAPEL, LINEA = "#1B2440", "#5B6480", "#F4F5FA", "#E1E4EE"
PERRO, PERRO_FONDO, PERRO_TEXTO = "#F5A524", "#FFF3D9", "#7A4B00"
GATO, GATO_FONDO, GATO_TEXTO = "#7C5CFC", "#EEE9FF", "#4527B8"
ACCION, ACCION_OSCURO = "#0B7A6E", "#086157"   # verde azulado: botones y estados correctos
COLOR = {"dog": (PERRO, PERRO_FONDO, PERRO_TEXTO), "cat": (GATO, GATO_FONDO, GATO_TEXTO)}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Figtree:wght@400;500;600;700&display=swap');

html, body, .stApp, [data-testid="stMarkdownContainer"], label, input, textarea, button {{font-family: 'Figtree', system-ui, sans-serif;}}
.stApp {{background: {PAPEL}; color: {TINTA};}}
[data-testid="stHeader"] {{background: transparent;}}
.block-container {{max-width: 1120px; padding-top: 1.6rem; padding-bottom: 4rem;}}
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stWidgetLabel"] p {{color: {TINTA};}}

/* ---- barra lateral ---- */
[data-testid="stSidebar"] {{background: #FFFFFF; border-right: 1px solid {LINEA};}}
[data-testid="stSidebar"] [data-testid="stAlertContainer"] {{border-radius: 12px;}}

/* ---- cabecera ---- */
.hero {{background: {TINTA}; color: #FFFFFF; border-radius: 24px; padding: 2rem 2.2rem 1.7rem 2.2rem; margin-bottom: 1.4rem;
    position: relative; overflow: hidden;}}
.hero h1 {{font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: clamp(2rem, 4.6vw, 3.1rem);
    line-height: 1.05; letter-spacing: -.02em; margin: 0 0 .6rem 0; padding: 0; color: #FFFFFF;}}
[data-testid="stMarkdownContainer"] .hero p.intro {{font-size: 1.08rem; line-height: 1.55; max-width: 60ch; margin: 0 0 1.3rem 0; color: #D5DAEC;}}
.hero p.intro strong {{color: #FFFFFF;}}
.hero .mascotas {{position: absolute; right: 1.8rem; top: .9rem; font-size: 4.4rem; line-height: 1; letter-spacing: -.12em;
    filter: drop-shadow(0 6px 10px rgba(0,0,0,.25)); user-select: none;}}
.pasos {{display: flex; flex-wrap: wrap; gap: .6rem;}}
.paso {{display: inline-flex; align-items: center; gap: .55rem; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.18);
    border-radius: 999px; padding: .38rem .95rem .38rem .4rem; font-size: .95rem; font-weight: 500; color: #FFFFFF;}}
.paso b {{display: inline-grid; place-items: center; width: 1.55rem; height: 1.55rem; border-radius: 50%; font-size: .85rem; font-weight: 700; color: {TINTA};}}
.paso.p1 b {{background: {PERRO};}} .paso.p2 b {{background: #FFFFFF;}} .paso.p3 b {{background: {GATO}; color: #FFFFFF;}}
@media (max-width: 700px) {{ .hero .mascotas {{display: none;}} .hero {{padding: 1.5rem 1.3rem;}} }}

/* ---- zona de carga ---- */
[data-testid="stFileUploader"] > label p {{font-weight: 600; font-size: 1.02rem;}}
[data-testid="stFileUploaderDropzone"] {{background: #FFFFFF; border: 2px dashed {ACCION}; border-radius: 18px; padding: 1.4rem;}}
[data-testid="stFileUploaderDropzone"]:hover {{background: #F0FAF8;}}
[data-testid="stFileUploaderDropzone"] button {{background: {ACCION}; color: #FFFFFF; border: 0; border-radius: 10px; font-weight: 600;}}
[data-testid="stFileUploaderDropzone"] button:hover {{background: {ACCION_OSCURO}; color: #FFFFFF;}}

/* ---- resumen del lote ---- */
.resumen {{display: flex; flex-wrap: wrap; gap: .6rem; margin: 1.2rem 0 .4rem 0;}}
.ficha {{display: inline-flex; align-items: baseline; gap: .45rem; background: #FFFFFF; border: 1px solid {LINEA}; border-radius: 14px;
    padding: .55rem 1rem; font-size: .98rem; color: {TENUE};}}
.ficha strong {{font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.5rem; font-weight: 800; color: {TINTA};}}
.ficha.perro {{background: {PERRO_FONDO}; border-color: {PERRO}; color: {PERRO_TEXTO};}}
.ficha.gato {{background: {GATO_FONDO}; border-color: {GATO}; color: {GATO_TEXTO};}}
.ficha.nada {{background: #F0F1F5; color: {TENUE};}}

/* ---- tarjeta de cada imagen: el borde lateral lleva el color de la especie ---- */
[class*="st-key-tarjeta-"] {{background: #FFFFFF; border: 1px solid {LINEA}; border-left: 10px solid {LINEA}; border-radius: 20px;
    padding: 1.3rem 1.5rem; margin-top: 1rem; box-shadow: 0 10px 28px -18px rgba(27,36,68,.35);}}
[class*="st-key-tarjeta-perro-"] {{border-left-color: {PERRO};}}
[class*="st-key-tarjeta-gato-"] {{border-left-color: {GATO};}}
[class*="st-key-tarjeta-nada-"] {{background: #FAFAFC;}}
[class*="st-key-tarjeta-"] [data-testid="stImage"] img {{border-radius: 16px; border: 1px solid {LINEA};}}
[class*="st-key-tarjeta-"] [data-testid="stCaptionContainer"] p {{color: {TENUE}; font-size: .82rem;}}

/* ---- resultado ---- */
[data-testid="stMarkdownContainer"] p.resultado {{font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.7rem; line-height: 1.1; white-space: nowrap;
    letter-spacing: -.015em; margin: 0 0 .55rem 0; color: {TINTA};}}
[data-testid="stMarkdownContainer"] p.resultado.perro {{text-decoration: underline; text-decoration-color: {PERRO}; text-decoration-thickness: 6px; text-underline-offset: 6px;}}
[data-testid="stMarkdownContainer"] p.resultado.gato {{text-decoration: underline; text-decoration-color: {GATO}; text-decoration-thickness: 6px; text-underline-offset: 6px;}}
.seguridad {{display: inline-block; border-radius: 999px; padding: .22rem .8rem; font-size: .88rem; font-weight: 600; margin-bottom: .9rem;}}
.seguridad.alta {{background: #DDF4EE; color: #075A50;}}
.seguridad.media {{background: {PERRO_FONDO}; color: {PERRO_TEXTO};}}
.seguridad.baja {{background: #FDE4E1; color: #8E1B12;}}
.barra {{display: grid; grid-template-columns: 5.2rem 1fr 3rem; align-items: center; gap: .6rem; margin: .32rem 0; font-size: .92rem;}}
.barra .pista {{height: 12px; background: #ECEEF4; border-radius: 99px; overflow: hidden;}}
.barra .relleno {{height: 100%; border-radius: 99px;}}
.barra .valor {{text-align: right; font-variant-numeric: tabular-nums; color: {TENUE};}}
.barra.leida {{font-weight: 700;}} .barra.leida .valor {{color: {TINTA};}}
.sin-animal {{display: flex; gap: .9rem; align-items: flex-start;}}
.sin-animal .icono {{font-size: 2.2rem; line-height: 1;}}
.sin-animal strong {{font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.35rem;}}
.sin-animal p {{margin: .2rem 0 0 0; color: {TENUE};}}

/* ---- formulario de adopción ---- */
[data-testid="stMarkdownContainer"] p.titulo-ficha {{font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.1rem; margin: 0 0 .5rem 0; white-space: nowrap;}}
[data-testid="stForm"] {{background: {PAPEL}; border: 1px solid {LINEA}; border-radius: 16px; padding: 1rem 1.1rem;}}
[class*="st-key-tarjeta-perro-"] [data-testid="stForm"] {{background: {PERRO_FONDO}55; border-color: {PERRO}66;}}
[class*="st-key-tarjeta-gato-"] [data-testid="stForm"] {{background: {GATO_FONDO}77; border-color: {GATO}55;}}
[data-testid="stForm"] input, [data-testid="stForm"] textarea {{background: #FFFFFF; border-radius: 10px;}}
[data-testid="stForm"] label p {{font-weight: 600; font-size: .92rem;}}
[data-testid="stFormSubmitButton"] button {{width: 100%; background: {ACCION}; color: #FFFFFF; border: 0; border-radius: 12px;
    font-weight: 700; padding: .55rem 1rem; transition: background .15s;}}
[data-testid="stFormSubmitButton"] button:hover {{background: {ACCION_OSCURO}; color: #FFFFFF;}}
[data-testid="stFormSubmitButton"] button p, [data-testid="stFileUploaderDropzone"] button p, [data-testid="stFileUploaderDropzone"] button span {{color: #FFFFFF;}}
[data-testid="stFormSubmitButton"] button:focus-visible, [data-testid="stFileUploaderDropzone"] button:focus-visible {{outline: 3px solid {TINTA}; outline-offset: 2px;}}

/* ---- modo técnico ---- */
[data-testid="stMetric"] {{background: #FFFFFF; border: 1px solid {LINEA}; border-radius: 12px; padding: .5rem .8rem;}}
[data-testid="stExpander"] details {{background: #FFFFFF; border: 1px solid {LINEA}; border-radius: 12px;}}
</style>
""", unsafe_allow_html=True)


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


def nivel_seguridad(confianza: float):
    if confianza >= 0.85:
        return "alta", "✅ Seguridad alta"
    if confianza >= 0.60:
        return "media", "🤔 Seguridad media"
    return "baja", "⚠️ Seguridad baja: conviene revisar la foto"


def barras(probabilidades: dict, clase: str) -> str:
    filas = ""
    for c in ("dog", "cat"):
        p = probabilidades.get(c, 0.0)
        leida = " leida" if c == clase else ""
        filas += (f'<div class="barra{leida}"><span>{EMOJI[c]} {ANIMAL[c].capitalize()}</span>'
                  f'<div class="pista"><div class="relleno" style="width:{p * 100:.0f}%;background:{COLOR[c][0]}"></div></div>'
                  f'<span class="valor">{pct(p)}</span></div>')
    return filas


def formulario_adopcion(clave: str, clase: str):
    """Formulario de muestra: por ahora los datos NO se envían ni se guardan en ningún lado."""
    animal = ANIMAL[clase]
    st.markdown(f'<p class="titulo-ficha">📝 Ficha del {animal}</p>', unsafe_allow_html=True)
    with st.form(f"form_{clave}", clear_on_submit=False):
        st.text_input("🏷️ Nombre", placeholder=f"Nombre del {animal}")
        c1, c2 = st.columns([2, 3])
        c1.number_input("🎂 Edad", min_value=0, max_value=30, value=1, step=1, help="Edad en años")
        c2.text_input("🧬 Raza", placeholder="Ej.: Criollo, Siamés…")
        st.text_area("💬 Motivo de adopción", placeholder=f"Cuéntanos por qué este {animal} busca un hogar…", height=90)
        enviado = st.form_submit_button("🏠 Enviar solicitud")
    if enviado:
        st.info("Esto es solo una vista previa del formulario: no se envió ningún dato.", icon="ℹ️")


# --------------------------------------------------------------------------- modo técnico
# Apagado: la app muestra solo lo que necesita quien la usa.
# Encendido: aparecen la URL de la API, el flujo, la versión del modelo, los tiempos y el JSON.
# También se puede abrir encendido con ?tecnico=1 al final de la URL de la app.
with st.sidebar:
    tecnico = st.toggle("🛠️ Modo técnico", value=st.query_params.get("tecnico") == "1",
                        help="Muestra cómo la app habla con la API: URL, versión del modelo, tiempos y respuesta JSON.")

intro = ("Esta app no tiene el modelo: envía tus imágenes a un <strong>servicio de inferencia</strong> en internet y muestra "
         "lo que responde. Si la imagen es un perro o un gato, aparece su ficha de adopción."
         if tecnico else
         "Sube las fotos de los perros y gatos que buscan hogar. La IA identifica si es un <strong>perro</strong> o un "
         "<strong>gato</strong> y, en ese caso, puedes completar su ficha de adopción.")
st.markdown(f"""
<div class="hero">
  <div class="mascotas" aria-hidden="true">🐶🐱</div>
  <h1>Clasificador de adopción</h1>
  <p class="intro">{intro}</p>
  <div class="pasos">
    <span class="paso p1"><b>1</b>Sube las fotos</span>
    <span class="paso p2"><b>2</b>La IA identifica al animal</span>
    <span class="paso p3"><b>3</b>Completa su ficha</span>
  </div>
</div>
""", unsafe_allow_html=True)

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
        if st.button("🔄 Reintentar"):
            st.cache_data.clear()
            st.rerun()
        st.stop()
    datos_versiones, _ = consultar("/versiones")
    opciones = [v["version"] for v in (datos_versiones or {}).get("versiones", [])] or ["v1"]
    por_defecto = (datos_versiones or {}).get("por_defecto") or opciones[0]
    version = por_defecto if por_defecto in opciones else opciones[0]
    if tecnico:
        st.success("API conectada", icon="🟢")
        version = st.radio("Versión del modelo", opciones, index=opciones.index(version),
                           format_func=lambda v: f"{v} (por defecto)" if v == por_defecto else v)
        st.markdown(f"[Abrir la documentación de la API]({API_URL}/docs)")
        st.code(f"Tú → esta app\n→ POST {API_URL.split('//')[-1]}/predecir\n→ modelo {version}\n→ JSON → esta app", language=None)
    else:
        st.success("Servicio listo", icon="🟢")

# --------------------------------------------------------------------------- imágenes
archivos = st.file_uploader("📸 Fotos de perros o gatos (PNG, JPG, JPEG, BMP o WEBP). Puedes subir varias.",
                            type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True)
if not archivos:
    st.info("Arrastra una o más fotos aquí arriba para empezar." if not tecnico
            else "Sube una o más imágenes para enviarlas a la API.", icon="👆")
    st.stop()

# Primero se analizan todas las imágenes (una sola vez gracias a la caché) para poder mostrar el resumen del lote.
resultados = []
with st.spinner("Enviando las imágenes a la API…" if tecnico else "Analizando las fotos…"):
    for archivo in archivos:
        try:
            resultados.append((predecir(archivo.name, archivo.getvalue(), archivo.type or "image/jpeg", version), None))
        except ErrorApi as e:
            resultados.append((None, e.args[0]))

validos = [res[0] for res, _ in resultados if res and res[0]["valido"]]
n_perros = sum(1 for r in validos if r["clase"] == "dog")
n_gatos = sum(1 for r in validos if r["clase"] == "cat")
n_otros = len(archivos) - len(validos)
st.markdown(
    '<div class="resumen">'
    f'<span class="ficha"><strong>{len(archivos)}</strong>{"foto" if len(archivos) == 1 else "fotos"} 📷</span>'
    f'<span class="ficha perro"><strong>{n_perros}</strong>{"perro" if n_perros == 1 else "perros"} 🐶</span>'
    f'<span class="ficha gato"><strong>{n_gatos}</strong>{"gato" if n_gatos == 1 else "gatos"} 🐱</span>'
    + (f'<span class="ficha nada"><strong>{n_otros}</strong>sin identificar ❔</span>' if n_otros else "")
    + '</div>', unsafe_allow_html=True)

# Cada imagen tiene su propia tarjeta: la foto a la izquierda y, a su lado, el resultado y la ficha de adopción.
for i, (archivo, (res, fallo)) in enumerate(zip(archivos, resultados)):
    r = res[0] if res else None
    especie = ("perro" if r["clase"] == "dog" else "gato") if r and r["valido"] else "nada"
    with st.container(key=f"tarjeta-{especie}-{i}"):
        valido = bool(r and r["valido"])
        if valido:
            izq, centro, der = st.columns([3, 3, 4], gap="large")
        else:
            izq, der = st.columns([3, 7], gap="large")
            centro = None
        with izq:
            st.image(archivo, caption=archivo.name, width="stretch")

        if fallo:
            with der:
                tipo_error, detalle = fallo
                if tipo_error == "timeout":
                    st.error(f"La API no respondió en {ESPERA} segundos. Intenta de nuevo: quizá se estaba despertando."
                             if tecnico else "El servicio tardó demasiado en responder. Intenta de nuevo.", icon="⏳")
                elif tipo_error == "red":
                    st.error(f"No se pudo hablar con la API: {detalle}" if tecnico
                             else "No se pudo analizar la imagen. Intenta de nuevo.", icon="📡")
                else:
                    st.error(f"La API respondió con el código {tipo_error}: {detalle}" if tecnico
                             else f"No se pudo analizar la imagen: {detalle}" if tipo_error < 500
                             else "El servicio tuvo un problema al analizar la imagen. Intenta de nuevo más tarde.", icon="🚫")
            continue

        _, codigo, ida_y_vuelta = res
        if not valido:
            with der:
                st.markdown('<div class="sin-animal"><div class="icono">🔍</div><div>'
                            '<strong>No encontramos un perro ni un gato</strong>'
                            '<p>Esta imagen no se puede registrar para adopción. Prueba con otra foto donde el animal se vea completo y de frente.</p>'
                            '</div></div>', unsafe_allow_html=True)
                if tecnico and r.get("parece"):
                    st.caption(f"El filtro vio: «{r['parece']}» (probabilidad de animal: {pct(r['p_animal'])}).")
        else:
            nivel, texto_nivel = nivel_seguridad(r["confianza"])
            with centro:
                st.markdown(f'<p class="resultado {especie}">{EMOJI[r["clase"]]} Es un {ANIMAL[r["clase"]]}</p>'
                            f'<span class="seguridad {nivel}">{texto_nivel} · {pct(r["confianza"])}</span>'
                            + barras(r["probabilidades"], r["clase"]), unsafe_allow_html=True)
                if tecnico:
                    st.caption(f"Modelo {r['version']}")
            with der:
                formulario_adopcion(f"{i}_{archivo.name}", r["clase"])

        if tecnico:
            c1, c2, c3 = st.columns(3)
            c1.metric("Código HTTP", codigo)
            c2.metric("Modelo", f"{r['tiempo_ms']:.0f} ms")
            c3.metric("Ida y vuelta", f"{ida_y_vuelta:.0f} ms", help="Lo que tardó todo: subir la imagen por internet, "
                      "que la API la lea y que vuelva la respuesta. La diferencia con el tiempo del modelo es la red.")
            with st.expander("Respuesta de la API en JSON"):
                st.json(r)
