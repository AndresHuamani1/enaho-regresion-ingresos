# 💼 Predicción del ingreso laboral mensual — ENAHO 2024 (INEI)

Proyecto 1 (Regresión) del curso **Machine Learning en producción - Despliegue web** (ENEI - INEI).

**Autor:** ANDRES WAGNER HUAMANI BLAS  
**Docente:** Mg. Orlando Advíncula Zeballos  
**App web:** https://enaho-ingreso-laboral.streamlit.app

## Contexto
Con los microdatos de la **Encuesta Nacional de Hogares (ENAHO) 2024**, módulo 500 *Empleo e Ingresos*, se estima el
**ingreso laboral mensual de la ocupación principal** (S/) de los trabajadores ocupados de 14 a 75 años, a partir de
sus características personales, su ubicación y su empleo.

- **Target:** `ingreso_mensual` = (I524A1 + D529T + I530A + D536) / 12
- **Numéricas:** `edad`, `horas_semanales`
- **Categóricas:** `sexo`, `nivel_educativo`, `area`, `region`, `categoria_ocupacional`, `tamano_empresa`, `sector`

## Modelado
Pipeline de scikit-learn: `ColumnTransformer` (StandardScaler + OneHotEncoder) + modelo, con tuning por `GridSearchCV` (CV de 5 particiones).

| Modelo (Test) | RMSE (S/) | MAE (S/) | MAPE | R² |
|---|---|---|---|---|
| **Gradient Boosting** ✅ | **796.8** | **535.6** | **0.85** | **0.515** |
| Random Forest | 802.7 | 539.2 | 0.88 | 0.508 |

Variables más importantes: tamaño de la empresa, nivel educativo y horas trabajadas.

## Archivos
| Archivo | Descripción |
|---|---|
| `01_entrenamiento_regresion.ipynb` | Exploración, pipeline, tuning, métricas, importancia y comprobación |
| `datos_ingresos_enaho2024.csv` | Base procesada (48 432 trabajadores) |
| `modelo_ingresos.joblib` | Mejor modelo (Pipeline completo) |
| `app_streamlit.py` | Aplicación web |
| `casos_prueba.csv` | Predicciones del notebook para comprobar la app |
| `requirements.txt` | Librerías con versiones fijas para el despliegue |

## Ejecutar localmente (VS Code)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app_streamlit.py
```

Fuente: INEI – ENAHO 2024, Metodología actualizada (https://proyectos.inei.gob.pe/microdatos/).
