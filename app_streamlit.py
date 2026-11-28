# =========================================================================================
# APP STREAMLIT - PROYECTO 1: REGRESIÓN (ENAHO 2024 - INEI)
# Predice el ingreso laboral mensual de un trabajador con el mejor modelo (Pipeline .joblib)
# -----------------------------------------------------------------------------------------
# En la terminal de VS Code (Ver / Terminal), con el ambiente virtual activado:
#     .\.venv\Scripts\activate
#     streamlit run app_streamlit.py
# =========================================================================================
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent
AUTORES = "Integrantes del grupo"          # <-- Colocar aquí los nombres del grupo

st.set_page_config(page_title="Ingreso laboral - ENAHO 2024", page_icon="💼", layout="wide")


# 01 ---------------------------------- Cargar el modelo -----------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load(CARPETA / "modelo_ingresos.joblib")


regressor = cargar_modelo()

# 02 ------------------- Opciones de los campos (iguales a la base de entrenamiento) -------------
NIVELES = ["Sin nivel / Inicial", "Primaria", "Secundaria", "Superior no universitaria",
           "Superior universitaria"]
REGIONES = ["Lima Metropolitana", "Costa Norte", "Costa Centro", "Costa Sur", "Sierra Norte",
            "Sierra Centro", "Sierra Sur", "Selva"]
CATEGORIAS = ["Empleado", "Obrero", "Independiente", "Empleador", "Trabajador del hogar"]
TAMANOS = ["Hasta 20 personas", "De 21 a 50", "De 51 a 100", "De 101 a 500", "Más de 500"]
SECTORES = ["Agropecuario y pesca", "Minería", "Manufactura", "Construcción", "Comercio",
            "Transporte", "Restaurantes y alojamiento", "Adm. pública, educación y salud",
            "Otros servicios"]

# 03 ------------------------------ Valores iniciales y reseteo -----------------------------
VALORES_INICIALES = {
    "edad": 35, "sexo": "Hombre", "nivel_educativo": "Secundaria", "area": "Urbano",
    "region": "Lima Metropolitana", "horas_semanales": 40, "categoria_ocupacional": "Empleado",
    "tamano_empresa": "Hasta 20 personas", "sector": "Comercio",
}
for clave, valor in VALORES_INICIALES.items():
    st.session_state.setdefault(clave, valor)


def resetear():
    for clave, valor in VALORES_INICIALES.items():
        st.session_state[clave] = valor
    st.session_state.pop("prediccion", None)


# 04 ------------------------------------- Título -------------------------------------------
st.title("💼 Predicción del ingreso laboral mensual")
st.markdown(
    "Modelo de **regresión** entrenado con microdatos de la **ENAHO 2024 (INEI)**, módulo "
    "*Empleo e Ingresos*. Completa las características del trabajador en la **barra lateral** "
    "y presiona **Predecir**.")
st.caption(f"Autores: {AUTORES} · Curso Machine Learning en Producción - Despliegue web (ENEI)")

# 05 ----------------------------- Formulario en la barra lateral ----------------------------
with st.sidebar.form("formulario"):
    st.header("👤 Trabajador")
    st.slider("Edad (años)", min_value=14, max_value=75, key="edad")
    st.radio("Sexo", ["Hombre", "Mujer"], horizontal=True, key="sexo")
    st.selectbox("Nivel educativo", NIVELES, key="nivel_educativo")

    st.header("📍 Ubicación")
    st.radio("Área", ["Urbano", "Rural"], horizontal=True, key="area")
    st.selectbox("Región (dominio geográfico)", REGIONES, key="region")

    st.header("🏢 Empleo")
    st.slider("Horas trabajadas a la semana", min_value=1, max_value=98, key="horas_semanales")
    st.selectbox("Categoría ocupacional", CATEGORIAS, key="categoria_ocupacional")
    st.select_slider("Tamaño de la empresa (personas)", options=TAMANOS, key="tamano_empresa")
    st.selectbox("Sector económico", SECTORES, key="sector")

    predecir = st.form_submit_button("Predecir", type="primary", width="stretch")

st.sidebar.button("Resetear", on_click=resetear, width="stretch")

# 06 --------------------------------------- Pestañas ----------------------------------------
tab_pred, tab_modelo, tab_check, tab_etica = st.tabs(
    ["🔮 Predicción", "📊 Sobre el modelo", "✅ Comprobación con VS Code", "⚖️ Ética"])

with tab_pred:
    if predecir:
        # DataFrame con las MISMAS columnas (y orden) que se usaron en el entrenamiento
        obs = pd.DataFrame({col: [st.session_state[col]] for col in VALORES_INICIALES})
        obs = obs[list(regressor.feature_names_in_)]
        st.session_state["prediccion"] = (obs, float(regressor.predict(obs)[0]))

    if "prediccion" in st.session_state:
        obs, target = st.session_state["prediccion"]
        st.write("DataFrame de entradas:")
        st.dataframe(obs, hide_index=True)
        st.markdown(
            f'<p style="font-size: 40px; color: green;">El ingreso laboral mensual estimado es: '
            f'<b>S/ {target:,.2f}</b></p>', unsafe_allow_html=True)
        if target < 0:
            st.warning("Perfil poco frecuente en los datos: el modelo predice un ingreso cercano a "
                       "S/ 0. Revisa las horas trabajadas y las demás características.")
        st.caption("Es el ingreso promedio esperado para trabajadores con un perfil similar; "
                   "no es el ingreso exacto de una persona.")
    else:
        st.info("👈 Completa el formulario de la barra lateral y presiona **Predecir**.")

with tab_modelo:
    st.subheader("Selección del mejor modelo (métricas en soles)")
    metricas = pd.read_csv(CARPETA / "metricas_modelos.csv")
    st.dataframe(metricas, hide_index=True)
    modelo_final = regressor.steps[-1][1]
    st.markdown(f"**Modelo desplegado:** `{type(modelo_final).__name__}` dentro de un Pipeline "
                "(StandardScaler para numéricas + OneHotEncoder para categóricas).")
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(CARPETA / "importancia_variables.png"),
                 caption="Importancia por permutación (aumento del RMSE)")
    with col2:
        st.image(str(CARPETA / "real_vs_predicho.png"), caption="Real vs predicho (test)")

with tab_check:
    st.subheader("Casos de prueba: notebook (VS Code) vs app web")
    st.markdown("Las predicciones del notebook se guardaron en `casos_prueba.csv`. Aquí se "
                "vuelven a calcular con el modelo desplegado: **deben coincidir**.")
    casos = pd.read_csv(CARPETA / "casos_prueba.csv")
    X_casos = casos[list(regressor.feature_names_in_)]
    casos["prediccion_app"] = regressor.predict(X_casos).round(2)
    casos["coinciden"] = np.where(np.isclose(casos["ingreso_predicho"], casos["prediccion_app"],
                                             atol=0.01), "✅ Sí", "❌ No")
    st.dataframe(casos.rename(columns={"ingreso_predicho": "prediccion_vscode"}), hide_index=True)

with tab_etica:
    st.subheader("Implicancias éticas")
    st.markdown(
        "- **Sesgo:** el modelo usa `sexo` y reproduce la brecha salarial observada en la ENAHO. "
        "Sirve para visibilizar brechas, **no** para fijar salarios ni decidir sobre personas.\n"
        "- **Incertidumbre:** la predicción tiene un error considerable (ver RMSE); es un promedio "
        "de perfiles similares.\n"
        "- **Privacidad:** se usan microdatos públicos y anonimizados del INEI.\n"
        "- **Representatividad:** no se usan factores de expansión; no son cifras oficiales.")

st.markdown("---")
st.caption("Fuente: INEI - Encuesta Nacional de Hogares (ENAHO) 2024, Metodología actualizada.")
