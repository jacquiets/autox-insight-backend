# Para guardar y cargar objetos de Python en formato binario (serialización del bundle del modelo).
import pickle
# Módulo de logging para registrar mensajes informativos, advertencias y errores en la ejecución del script.
import logging
# Para registrar la marca de tiempo exacta de cuándo se entrenó y compiló el modelo.
from datetime import datetime, timezone
# Para manejar rutas de archivos locales de forma multiplataforma.
from pathlib import Path

# Importa pandas para la carga y manipulación de datos tabulares (DataFrames).
import pandas as pd
# Importa numpy para operaciones matemáticas y matriciales de alto rendimiento.
import numpy as np
# Importa la clase XGBRegressor de la librería xgboost para entrenar nuestro algoritmo de regresión de gradiente potenciado (Gradient Boosting).
from xgboost import XGBRegressor
# Importa train_test_split para dividir el dataset, y cross_val_score para realizar validación cruzada.
from sklearn.model_selection import train_test_split, cross_val_score
# Importa métricas de error: MAE (Error Absoluto Medio) y MAPE (Error Porcentual Absoluto Medio) desde scikit-learn.
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

# Configura el sistema de logging para imprimir la fecha, el nivel de severidad y el mensaje descriptivo en consola.
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
# Instancia el objeto logger para registrar los eventos ocurridos dentro de este script.
log = logging.getLogger(__name__)

# Define la ruta raíz del directorio de ML (donde reside este archivo de entrenamiento).
ROOT_ML = Path(__file__).parent
# Define la ruta absoluta al archivo CSV de datos limpios generado por el ETL.
CLEAN = ROOT_ML / "data" / "clean" / "demanda_mensual.csv"
# Ruta donde se guardará el modelo serializado (model.pkl) tras aprobar las validaciones de calidad.
MODEL_OUT = ROOT_ML / "model.pkl"

# Lista de variables predictivas (features) de entrada ordenadas requeridas por el modelo.
FEATURE_COLS = ["codigo_enc", "mes", "anio", "km_enc", "tipo_enc", "rotacion_enc"]
# Nombre de la columna objetivo (target) que contiene la cantidad de repuestos demandados a predecir.
TARGET_COL = "cantidad_total"

# Umbral que define repuestos con demanda significativa para el negocio (alta rotación).
HIGH_ROTATION_MIN = 5
# Umbral máximo de error wMAPE (Weighted MAPE) tolerado para promover automáticamente un modelo a producción (60%).
WMAPE_GATE = 60.0
# Cantidad mínima de meses con registros históricos para considerar confiable la predicción sobre un SKU.
CONFIDENCE_MIN_OBS = 4
# Identificador de versión semántica del modelo de Machine Learning.
MODEL_VERSION = "3.0"


# Función encargada de cargar el archivo CSV de datos limpios para el entrenamiento.
def load_data() -> pd.DataFrame:
    # Si el archivo CSV no existe físicamente en el disco.
    if not CLEAN.exists():
        # Lanza una excepción indicando que se debe ejecutar primero el ETL.
        raise FileNotFoundError(
            # Mensaje explicativo con la sugerencia de comando.
            f"No se encontró {CLEAN}.\n"
            "Ejecuta primero: python ml/etl/etl_from_supabase.py"
        )
    # Lee el archivo CSV y lo carga en un DataFrame de pandas.
    df = pd.read_csv(CLEAN)
    # Registra en logs la cantidad de filas leídas y SKUs únicos encontrados.
    log.info(f"Dataset cargado: {len(df)} filas, {df['producto_id'].nunique()} repuestos únicos")
    # Retorna el DataFrame.
    return df


# Función encargada de preprocesar y codificar las variables de entrada para el modelo XGBoost.
def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Copia el DataFrame original para evitar mutaciones accidentales en memoria.
    df = df.copy()

    # Genera un mapa (diccionario) que asigna a cada SKU único de repuesto un número secuencial entero ordenado (Label Encoding).
    repuesto_map = {v: i for i, v in enumerate(sorted(df["producto_id"].unique()))}
    # Aplica el mapa codificando la columna 'producto_id' en una nueva columna numérica 'codigo_enc'.
    df["codigo_enc"] = df["producto_id"].map(repuesto_map)

    # Extrae y normaliza el campo del tipo de orden de trabajo (tipo_ot_desc).
    tipo_series = df.get("tipo_ot_desc", pd.Series([""] * len(df))).fillna("").astype(str)
    # Crea un mapa numérico (Label Encoding) para codificar los tipos de orden de trabajo.
    tipo_map = {v: i for i, v in enumerate(sorted(tipo_series.unique()))}
    # Mapea los tipos a valores numéricos en la columna 'tipo_enc'.
    df["tipo_enc"] = tipo_series.map(tipo_map)

    # Convierte la columna de kilometraje promedio a numérico y aplica escala logarítmica (log(1 + x)) para mitigar la influencia de outliers.
    df["km_enc"] = np.log1p(pd.to_numeric(df["km_promedio"], errors="coerce").fillna(0))

    # Convierte la cantidad de órdenes de trabajo (n_ots) que solicitaron el repuesto a número flotante para alimentar al modelo.
    df["rotacion_enc"] = pd.to_numeric(df.get("n_ots", 1), errors="coerce").fillna(1)

    # Agrupa por SKU para calcular su densidad histórica (meses activos) y su magnitud de demanda mediana.
    perfil = (
        # Agrupa.
        df.groupby("producto_id")
        # Registra el recuento de meses activos ('obs_count') y la mediana de demanda de cada SKU ('demanda_med').
        .agg(obs_count=("cantidad_total", "size"),
             demanda_med=("cantidad_total", "median"))
        # Limpia los índices.
        .reset_index()
    )
    # Estructura el perfil en un diccionario para búsquedas O(1) de confianza en runtime.
    sku_profile = {
        # Código de repuesto como clave.
        row["producto_id"]: {
            # Recuento de meses activos.
            "obs_count": int(row["obs_count"]),
            # Mediana de unidades.
            "demanda_med": float(row["demanda_med"]),
        }
        # Itera sobre el perfil agrupado.
        for _, row in perfil.iterrows()
    }

    # Convierte el valor del target a número flotante para el modelo.
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    # Descarta registros que contengan valores nulos (NaN) en las variables predictivas o el target.
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    # Conserva únicamente registros donde la demanda del target sea estrictamente mayor a 0.
    df = df[df[TARGET_COL] > 0]

    # Registra la cantidad final de registros válidos listos para el entrenamiento.
    log.info(f"Filas válidas para entrenamiento: {len(df)}")
    # Registra las estadísticas básicas de demanda (mínimo, promedio, máximo) en la consola.
    log.info(f"  Target — min: {df[TARGET_COL].min():.1f} | "
             f"media: {df[TARGET_COL].mean():.2f} | max: {df[TARGET_COL].max():.1f}")

    # Consolida los mapeos y valores por defecto del preprocesamiento en el diccionario 'encoder'.
    encoder = {
        # Mapa de SKU.
        "repuesto_map": repuesto_map,
        # Mapa de tipo OT.
        "tipo_map": tipo_map,
        # Perfil histórico de SKU.
        "sku_profile": sku_profile,
        # Año por defecto (moda del dataset).
        "anio_default": int(df["anio"].mode()[0]),
        # Mediana del kilometraje para completar nulos.
        "km_default": float(pd.to_numeric(df["km_promedio"], errors="coerce").median()),
        # Tipo por defecto.
        "tipo_default": 0,
        # Rotación por defecto.
        "rotacion_default": 1,
        # Almacena el umbral de observaciones para la confianza en producción.
        "confidence_min_obs": CONFIDENCE_MIN_OBS,
        # Almacena el valor de corte para repuestos de alta rotación.
        "high_rotation_min": HIGH_ROTATION_MIN,
    }
    # Retorna el dataset depurado listo para el entrenamiento y el diccionario encoder.
    return df[FEATURE_COLS + [TARGET_COL]], encoder


# Función que calcula el wMAPE (Weighted Mean Absolute Percentage Error) para evaluar demanda intermitente de forma robusta.
def _wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Suma absoluta de todas las demandas reales observadas.
    denom = np.sum(np.abs(y_true))
    # Evita la división entre 0 si no hay observaciones reales.
    if denom == 0:
        # Devuelve 0.0.
        return 0.0
    # Retorna la suma absoluta de errores dividida entre la demanda real por 100 para obtener porcentaje.
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100)


# Función encargada de realizar la partición de datos, entrenar el regresor XGBoost y reportar el rendimiento.
def train(df: pd.DataFrame) -> tuple[XGBRegressor, dict]:
    # Divide las variables predictivas (X).
    X = df[FEATURE_COLS].values
    # Divide la variable objetivo a predecir (y).
    y = df[TARGET_COL].values

    # Determina dinámicamente el tamaño de la partición de pruebas. Si el dataset es menor a 300, usa 15%, sino 20%.
    n = len(df)
    test_size = 0.15 if n < 300 else 0.20

    # Divide aleatoriamente los conjuntos de entrenamiento (train) y prueba (test) fijando la semilla aleatoria en 42 para reproducibilidad.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Configura e instancia los hiperparámetros del regresor XGBoost calibrados para predecir series intermitentes y evitar sobreajuste.
    model = XGBRegressor(
        # Cantidad de árboles de decisión en paralelo.
        n_estimators=200,
        # Altura máxima permitida de cada árbol.
        max_depth=4,
        # Tasa de aprendizaje o velocidad de ajuste en cada iteración.
        learning_rate=0.05,
        # Proporción de muestras aleatorias utilizadas para entrenar cada árbol.
        subsample=0.8,
        # Proporción de columnas (features) seleccionadas aleatoriamente por árbol.
        colsample_bytree=0.8,
        # Peso mínimo requerido en un nodo hoja para permitir la división (evita sobreajustar ruido).
        min_child_weight=3,
        # Regularización L1 para forzar la nulidad de variables poco influyentes.
        reg_alpha=0.1,
        # Regularización L2 para estabilizar coeficientes.
        reg_lambda=1.0,
        # Semilla de reproducibilidad.
        random_state=42,
        # Evalúa el error absoluto medio durante las iteraciones de entrenamiento.
        eval_metric="mae",
    )

    # Entrena el modelo XGBoost utilizando los datos de entrenamiento y valida sobre los datos de prueba.
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Realiza la inferencia sobre el subconjunto de prueba para evaluar la precisión del modelo entrenado.
    y_pred = model.predict(X_test)
    # Calcula el MAE del conjunto de prueba.
    mae = mean_absolute_error(y_test, y_pred)
    # Calcula el MAPE global tradicional del conjunto de prueba.
    mape_global = mean_absolute_percentage_error(y_test, y_pred) * 100
    # Calcula el wMAPE ponderado para corregir la distorsión del MAPE clásico en SKUs de baja demanda.
    wmape = _wmape(y_test, y_pred)

    # Genera una máscara booleana para evaluar el MAPE únicamente sobre los repuestos de alta demanda comercial.
    mask_alta = y_test >= HIGH_ROTATION_MIN
    # Si existen repuestos con alta rotación en el subconjunto de evaluación.
    if mask_alta.sum() > 0:
        # Calcula el MAPE porcentual de la alta rotación.
        mape_alta = mean_absolute_percentage_error(y_test[mask_alta], y_pred[mask_alta]) * 100
        # Calcula el MAE físico (margen en unidades reales) de la alta rotación.
        mae_alta = mean_absolute_error(y_test[mask_alta], y_pred[mask_alta])
    # En caso de no contar con SKUs de alta rotación en el test.
    else:
        # Define las métricas como Not A Number (NaN).
        mape_alta = float("nan")
        # Define MAE como NaN.
        mae_alta = float("nan")

    # Imprime en la consola el reporte consolidado de las métricas obtenidas.
    log.info("── MÉTRICAS DE EVALUACIÓN ──────────────────────────────────")
    log.info(f"  MAE (test):            {mae:.4f} unidades")
    log.info(f"  MAPE global (test):    {mape_global:.2f}%  (infla por demanda intermitente)")
    log.info(f"  wMAPE (test):          {wmape:.2f}%  ← métrica de gate")
    log.info(f"  MAPE alta rotación:    {mape_alta:.2f}%  (SKUs con demanda ≥ {HIGH_ROTATION_MIN})")
    log.info(f"  MAE alta rotación:     {mae_alta:.2f} unidades")

    # Realiza una validación cruzada robusta (cross validation de 3 iteraciones) para descartar sobreajustes y estimar estabilidad.
    cv_scores = cross_val_score(model, X, y, cv=3, scoring="neg_mean_absolute_error")
    # Registra en consola el MAE promedio obtenido en la validación cruzada.
    log.info(f"  MAE cross-val (3fold): {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Mapea e imprime el nivel de importancia de cada una de las variables predictivas según la ganancia en el modelo.
    feat_imp = dict(zip(FEATURE_COLS, model.feature_importances_))
    # Cabecera de importancia en logs.
    log.info("  Feature importance:")
    # Imprime la lista ordenada por nivel de peso de mayor a menor.
    for feat, imp in sorted(feat_imp.items(), key=lambda x: -x[1]):
        log.info(f"     {feat:15s}: {imp:.4f}")

    # Estructura y redondea las métricas de rendimiento en un diccionario.
    metrics = {
        "mae": round(float(mae), 4),
        "mape_global": round(float(mape_global), 2),
        "wmape": round(float(wmape), 2),
        # Retorna el MAPE de alta rotación si es válido, de lo contrario None.
        "mape_alta_rotacion": round(float(mape_alta), 2) if mape_alta == mape_alta else None,
        # Retorna el MAE de alta rotación si es válido, de lo contrario None.
        "mae_alta_rotacion": round(float(mae_alta), 2) if mae_alta == mae_alta else None,
        "mae_cross_val": round(float(-cv_scores.mean()), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "wmape_gate": WMAPE_GATE,
        "feature_importance": {k: round(float(v), 4) for k, v in feat_imp.items()},
    }
    # Devuelve la instancia del modelo XGBoost entrenada y su diccionario de métricas.
    return model, metrics


# Función que evalúa si el nuevo modelo cumple con los requisitos mínimos de error para ser promovido a producción.
def passes_gate(metrics: dict) -> bool:
    # Extrae el wMAPE del modelo evaluado (por defecto infinito en caso de ausencia).
    wmape = metrics.get("wmape", float("inf"))
    # Extrae el límite establecido (por defecto la constante WMAPE_GATE).
    gate = metrics.get("wmape_gate", WMAPE_GATE)
    # Valida la condición: el error wMAPE debe ser menor o igual al umbral gate.
    ok = wmape <= gate
    # Si la validación es aprobada.
    if ok:
        # Registra en logs confirmando que el modelo es apto para producción.
        log.info(f"✅ GATE OK: wMAPE {wmape:.2f}% ≤ umbral {gate:.2f}% → modelo apto para producción.")
    # Si el modelo tiene un porcentaje de error inaceptable.
    else:
        # Lanza una advertencia indicando que el modelo se descarta por baja calidad predictiva.
        log.warning(f"⛔ GATE FALLIDO: wMAPE {wmape:.2f}% > umbral {gate:.2f}% → modelo NO se promueve.")
    # Devuelve el estado booleano de la validación.
    return ok


# Función que construye el diccionario consolidado (bundle) con el modelo, encoders y metadatos.
def build_bundle(model: XGBRegressor, encoder: dict, metrics: dict) -> dict:
    # Retorna el diccionario con toda la estructura para persistir en model.pkl.
    return {
        # El objeto modelo XGBoost entrenado.
        "model": model,
        # Los encoders.
        "encoder": encoder,
        # El orden de las features.
        "feature_cols": FEATURE_COLS,
        # La columna target.
        "target_col": TARGET_COL,
        # La versión semántica del modelo.
        "version": MODEL_VERSION,
        # Las métricas calculadas.
        "metrics": metrics,
        # Marca de tiempo de compilación del modelo en formato ISO UTC.
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


# Función principal reutilizable que desencadena todo el flujo de entrenamiento del modelo de Machine Learning.
def run(force: bool = False) -> dict:
    # 1. Carga los datos limpios de la base de datos local generada en el ETL.
    df_raw = load_data()
    # 2. Genera los encoders y variables codificadas.
    df_feat, encoder = build_features(df_raw)
    # 3. Entrena el modelo y calcula las métricas.
    model, metrics = train(df_feat)
    # 4. Construye el bundle consolidado del modelo.
    bundle = build_bundle(model, encoder, metrics)

    # Evalúa si se promueve a producción (pasa el gate de calidad o si se forzó la promoción de forma explícita).
    promoted = passes_gate(metrics) or force
    # Si califica para ser promovido.
    if promoted:
        # Abre el archivo model.pkl de salida en modo escritura binaria.
        with open(MODEL_OUT, "wb") as f:
            # Serializa el bundle completo en el archivo utilizando pickle.
            pickle.dump(bundle, f)
        # Registra el éxito del guardado en disco en consola.
        log.info(f"✅ Modelo v{MODEL_VERSION} guardado en {MODEL_OUT}")
    # En caso de descartarse el modelo por alto wMAPE.
    else:
        # Advierte que el modelo no fue guardado y se conserva el archivo model.pkl anterior.
        log.warning("⚠️  model.pkl NO fue actualizado (el modelo vigente se conserva).")

    # Retorna un diccionario resumen útil para reportar los resultados del pipeline en caliente al backend.
    return {
        "promoted": promoted,
        "forced": force,
        "version": MODEL_VERSION,
        "trained_at": bundle["trained_at"],
        "metrics": metrics,
        "known_parts": len(encoder["repuesto_map"]),
    }


# Si este script es ejecutado directamente desde la terminal del sistema operativo.
if __name__ == "__main__":
    # Importa sys para inspeccionar los argumentos enviados por la terminal.
    import sys
    # Verifica si la bandera de forzado "--force" fue enviada al ejecutar el archivo.
    force_flag = "--force" in sys.argv
    # Corre el pipeline de entrenamiento.
    result = run(force=force_flag)
    # Imprime en la consola el informe de resumen estructurado del reentrenamiento.
    print("\n=== RESULTADO DEL ENTRENAMIENTO ===")
    print(f"  Promovido a producción: {result['promoted']}")
    print(f"  wMAPE: {result['metrics']['wmape']}%  (gate: {result['metrics']['wmape_gate']}%)")
    print(f"  MAPE alta rotación: {result['metrics']['mape_alta_rotacion']}%")
    print(f"  MAE: {result['metrics']['mae']} unidades")
    print(f"  Repuestos conocidos: {result['known_parts']}")

