# Importa la librería pickle para serializar y deserializar objetos de Python (usado para cargar el modelo .pkl guardado en disco).
import pickle
# Importa la librería de logging para registrar eventos e información en consola/servidor.
import logging
# Importa la librería matemática estándar de Python 'math' para funciones como exponenciales y logaritmos.
import math
# Importa la clase Path del módulo pathlib para gestionar rutas de archivos de manera independiente del sistema operativo.
from pathlib import Path
# Importa el tipo estático Optional para indicar que un campo puede aceptar valores nulos (None).
from typing import Optional

# Importa numpy para operaciones numéricas avanzadas y manejo de vectores multidimensionales (arrays).
import numpy as np
# Importa httpx para realizar peticiones HTTP asíncronas o síncronas a servidores externos (ej. descargar el modelo desde Supabase Storage).
import httpx
# Importa APIRouter para manejar rutas agrupadas y HTTPException para emitir errores HTTP estructurados en FastAPI.
from fastapi import APIRouter, HTTPException
# Importa BaseModel (esquema base) y Field (metadatos/validaciones de campos) de Pydantic.
from pydantic import BaseModel, Field

# Instancia un logger con el nombre del módulo actual para registrar eventos y depurar el flujo del modelo.
log = logging.getLogger(__name__)

# Instancia el enrutador para agrupar todas las rutas relacionadas con Machine Learning.
router = APIRouter()

# Define la ruta absoluta al archivo del modelo entrenado.
# '__file__' es la ubicación actual. '.parents[4]' sube 5 niveles en la estructura de carpetas y accede a 'ml/model.pkl'.
_MODEL_PATH = Path(__file__).resolve().parents[4] / "ml" / "model.pkl"
# Inicializa una variable global vacía que almacenará el diccionario con el modelo y el encoder cargados.
_bundle: dict = {}

# Define la constante de umbral de negocio (80%) para determinar si una predicción es de Alta Confiabilidad.
CONFIDENCE_HIGH_THRESHOLD = 0.80


# Define la función encargada de cargar el archivo del modelo XGBoost de disco a la memoria RAM.
def load_model() -> None:
    # Hace referencia a la variable global _bundle para poder asignarle el modelo cargado.
    global _bundle
    # Verifica si el archivo model.pkl no existe físicamente en la ruta local.
    if not _MODEL_PATH.exists():
        # Registra un log informando que el archivo no está e intentará descargarlo desde el storage remoto de Supabase.
        log.info(f"model.pkl no encontrado en {_MODEL_PATH}. Intentando descargar desde Supabase Storage...")
        # Importación tardía (lazy import) de la configuración global para evitar problemas de dependencias circulares.
        from app.core.config import settings
        # Verifica que la URL y la clave de Supabase estén configuradas.
        if settings.SUPABASE_URL and settings.SUPABASE_KEY:
            # Intenta realizar la descarga.
            try:
                # Crea las carpetas intermedias en la ruta destino si es que no existen en el servidor.
                _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                # Envía una petición GET para descargar el modelo v4 preferente de Supabase Storage.
                resp = httpx.get(
                    # Construye la URL de descarga del bucket modelos-ia de Supabase.
                    f"{settings.SUPABASE_URL}/storage/v1/object/modelos-ia/model-v4.pkl",
                    # Envía los encabezados de autenticación obligatorios de Supabase.
                    headers={
                        "Authorization": f"Bearer {settings.SUPABASE_KEY}",
                        "apikey": settings.SUPABASE_KEY
                    },
                    # Establece un tiempo de espera de 30 segundos.
                    timeout=30
                )
                # Si no se encuentra el modelo v4 (código distinto de 200).
                if resp.status_code != 200:
                    # Intenta descargar el modelo v3 por defecto (fallback).
                    resp = httpx.get(
                        f"{settings.SUPABASE_URL}/storage/v1/object/modelos-ia/model.pkl",
                        headers={
                            "Authorization": f"Bearer {settings.SUPABASE_KEY}",
                            "apikey": settings.SUPABASE_KEY
                        },
                        timeout=30
                    )
                # Verifica si la respuesta HTTP es exitosa (lanza excepción si hay códigos 4xx o 5xx).
                resp.raise_for_status()
                # Abre el archivo local del modelo en modo escritura binaria ('wb').
                with open(_MODEL_PATH, "wb") as f:
                    # Escribe el contenido del archivo descargado.
                    f.write(resp.content)
                # Registra en logs que la descarga se completó con éxito.
                log.info(f"Modelo descargado desde Supabase Storage ({len(resp.content)} bytes)")
            # Captura fallos de conexión, timeouts o errores de escritura.
            except Exception as e:
                # Registra un warning informando que falló la descarga del modelo.
                log.warning(f"No se pudo descargar modelo desde Storage: {e}")

    # Si tras intentar la descarga el archivo sigue sin existir localmente.
    if not _MODEL_PATH.exists():
        # Registra un warning indicando la ausencia del modelo y que los endpoints retornarán un error 503 Service Unavailable.
        log.warning(f"model.pkl no encontrado en {_MODEL_PATH}. Endpoints /ml/* degradados a 503.")
        # Limpia la variable global para evitar errores.
        _bundle = {}
        # Finaliza la ejecución de la función.
        return
    # Abre el archivo model.pkl en modo lectura binaria ('rb').
    with open(_MODEL_PATH, "rb") as f:
        # Deserializa y carga el diccionario binario en la variable global '_bundle' utilizando pickle.
        _bundle = pickle.load(f)
    # Extrae el encoder de codificación de variables categóricas guardado en el bundle.
    encoder = _bundle.get("encoder", {})
    # Extrae el diccionario con las métricas registradas durante el entrenamiento del modelo.
    metrics = _bundle.get("metrics", {})
    # Registra un log informando que el modelo se cargó exitosamente en RAM junto a sus metadatos básicos y métricas.
    log.info(
        # Muestra la versión del modelo.
        f"Modelo ML cargado (demand-forecast v{_bundle.get('version', '?')}) | "
        # Muestra la cantidad de SKUs que el modelo aprendió a reconocer y codificar.
        f"{len(encoder.get('repuesto_map', {}))} repuestos conocidos | "
        # Muestra la métrica wMAPE (Weighted Mean Absolute Percentage Error) en porcentaje.
        f"wMAPE={metrics.get('wmape', '?')}%"
    )


# Define la función para recargar el modelo desde disco (hot-reload tras un reentrenamiento en caliente).
def reload_model() -> None:
    # Llama a la función 'load_model' para leer el archivo actualizado del disco.
    load_model()


# Esquema que valida la estructura del JSON enviado por el cliente para hacer una predicción.
class PredictRequest(BaseModel):
    # Campo obligatorio: código único del repuesto.
    codigo_repuesto: str = Field(
        ...,
        description="Código exacto del repuesto en Supabase (producto_id / c_repuesto)",
        examples=["01001-01001", "FILTRO-01"],
    )
    # Campo obligatorio: mes del año para la predicción (debe ser de 1 a 12).
    mes: int = Field(..., ge=1, le=12, description="Mes objetivo de la predicción (1-12)")
    # Campo opcional: año de predicción. Si se omite, se usa el configurado por defecto.
    anio: Optional[int] = Field(
        None, description="Año objetivo. Si se omite, usa el año más frecuente del entrenamiento."
    )
    # Campo opcional: kilometraje del vehículo. Debe ser mayor o igual a 0.
    km: Optional[float] = Field(
        None, ge=0,
        description="Kilometraje promedio del vehículo. Si se omite, usa la mediana histórica.",
    )


# Esquema que define la estructura JSON que retornará el endpoint de predicción.
class PredictResponse(BaseModel):
    # Código del repuesto consultado.
    codigo_repuesto: str
    # Mes consultado.
    mes: int
    # Año consultado.
    anio: int
    # Cantidad física de repuestos que se proyecta demandar en dicho período.
    cantidad_estimada: float = Field(..., description="Unidades estimadas a demandar en ese mes")
    # Confianza real de la predicción, acotada de 0.0 a 1.0.
    confianza: float = Field(..., ge=0.0, le=1.0, description="Nivel de confianza calculado (0-1)")
    # Booleano que define si supera el umbral del 80%.
    alta_confiabilidad: bool = Field(
        ..., description=f"True si confianza ≥ {CONFIDENCE_HIGH_THRESHOLD:.0%} (umbral de negocio)"
    )
    # Etiqueta textual legible indicando el grado de confianza.
    etiqueta_confianza: str = Field(
        ..., description="'Alta Confiabilidad' | 'Confianza Media' | 'Extrapolación (baja confianza)'"
    )
    # Define si el repuesto existía en el dataset histórico de entrenamiento.
    repuesto_conocido: bool = Field(
        ..., description="True si el repuesto fue visto durante el entrenamiento"
    )
    # Cantidad de meses con registro histórico que tiene este repuesto en almacén.
    observaciones_historicas: int = Field(
        ..., description="Nº de meses de historia que tiene este SKU (base de la confianza)"
    )
    # Error absoluto medio del modelo de respaldo para tener una referencia física de margen de error.
    mae_referencia: float = Field(..., description="MAE del modelo (margen de error promedio en unidades)")
    # Texto redactado de forma didáctica para mostrarle al usuario final la justificación de la confianza.
    explicacion: str = Field(..., description="Explicación legible de la confianza para el usuario")


# Esquema interno para estructurar las métricas de rendimiento del modelo.
class MetricsBlock(BaseModel):
    # Mean Absolute Error (Error Absoluto Medio).
    mae: Optional[float] = None
    # Mean Absolute Percentage Error (Error Porcentual Absoluto Medio) global.
    mape_global: Optional[float] = None
    # Weighted Mean Absolute Percentage Error (MAPE Ponderado).
    wmape: Optional[float] = None
    # MAPE enfocado a repuestos de alta rotación.
    mape_alta_rotacion: Optional[float] = None
    # MAE enfocado a repuestos de alta rotación.
    mae_alta_rotacion: Optional[float] = None
    # Umbral de calidad del Wmape establecido en el entrenamiento.
    wmape_gate: Optional[float] = None
    # Diccionario con el peso o importancia de cada variable (feature importance) en el modelo.
    feature_importance: Optional[dict] = None


# Esquema que define la respuesta del estado y salud global del modelo de Machine Learning.
class MLStatusResponse(BaseModel):
    # Booleano que indica si el modelo está activo en la memoria RAM del servidor.
    modelo_cargado: bool
    # Algoritmo utilizado.
    algoritmo: str = "XGBoost Regressor"
    # Nombre del modelo.
    modelo: str = "demand-forecast"
    # Versión del modelo cargada.
    version: Optional[str] = None
    # Cantidad total de repuestos codificados y mapeados.
    repuestos_conocidos: Optional[int] = None
    # Fecha de entrenamiento del modelo.
    entrenado_en: Optional[str] = None
    # Lista de variables de entrada requeridas por el modelo.
    features: list[str] = []
    # Límite configurado para alta confiabilidad.
    umbral_alta_confiabilidad: float = CONFIDENCE_HIGH_THRESHOLD
    # Métricas detalladas del rendimiento del modelo.
    metrics: Optional[MetricsBlock] = None


# Función para calcular la confianza real en runtime combinando densidad histórica y rotación (RF-10).
def _compute_confidence(codigo: str, cantidad: float) -> tuple[float, int]:
    # Obtiene el encoder cargado en el bundle.
    encoder = _bundle.get("encoder", {})
    # Obtiene el diccionario con los perfiles históricos de densidad de cada SKU.
    profile: dict = encoder.get("sku_profile", {})
    # Número de observaciones (meses) mínimo recomendado para considerar que hay historia confiable (por defecto 4).
    min_obs = encoder.get("confidence_min_obs", 4)
    # Cantidad mínima mensual para considerar un repuesto de alta rotación (por defecto 5).
    high_rot = encoder.get("high_rotation_min", 5)

    # Busca la información histórica del SKU específico.
    info = profile.get(codigo)
    # Si el repuesto no tiene registro histórico en la base de datos (repuesto totalmente nuevo).
    if info is None:
        # Retorna una confianza fija de 0.40 (extrapolación) y 0 observaciones históricas.
        return 0.40, 0

    # Obtiene la cantidad de meses que registran movimientos para este repuesto.
    obs = int(info.get("obs_count", 0))
    # Obtiene la demanda mediana histórica por mes del repuesto.
    demanda_med = float(info.get("demanda_med", 1.0))

    # Factor de densidad histórica (crece asintóticamente hacia 1 a mayor número de observaciones).
    dens = 1.0 - math.exp(-obs / max(min_obs, 1) * 0.9)

    # Factor de rotación / magnitud de demanda (penaliza SKUs esporádicos porque su error relativo en % es muy alto).
    mag = min(1.0, (demanda_med / (high_rot * 2.0)) + 0.35)

    # Calcula la confianza combinando ambos factores (60% peso a densidad histórica y 40% a rotación del SKU).
    confianza = 0.35 + 0.65 * (0.6 * dens + 0.4 * mag)
    # Limita la confianza para que nunca supere 0.95 ni baje de 0.0 y la redondea a 2 decimales.
    confianza = round(max(0.0, min(0.95, confianza)), 2)
    # Retorna la tupla de confianza y la cantidad de observaciones.
    return confianza, obs


# Función que retorna la etiqueta cualitativa de confianza según el valor numérico obtenido.
def _label_for(confianza: float) -> str:
    # Si la confianza es igual o superior al umbral configurado (80%).
    if confianza >= CONFIDENCE_HIGH_THRESHOLD:
        # Retorna Alta Confiabilidad.
        return "Alta Confiabilidad"
    # Si la confianza está en el rango intermedio del 60% al 79%.
    if confianza >= 0.60:
        # Retorna Confianza Media.
        return "Confianza Media"
    # Si la confianza es inferior al 60%.
    return "Extrapolación (baja confianza)"


# Función que redacta una justificación textual didáctica de la confianza calculada para el usuario final.
def _explain(confianza: float, obs: int, conocido: bool) -> str:
    # Si el repuesto no es conocido por el modelo.
    if not conocido:
        # Retorna advertencia didáctica de SKU nuevo.
        return (
            "Repuesto NUEVO para el modelo: la predicción es una extrapolación. "
            "Se recomienda validación manual del Jefe de Almacén."
        )
    # Si es de alta confiabilidad.
    if confianza >= CONFIDENCE_HIGH_THRESHOLD:
        # Retorna explicación didáctica de SKU con datos sólidos.
        return (
            f"SKU con {obs} meses de historia y rotación estable: el modelo predice "
            f"con alta confiabilidad (≥ {CONFIDENCE_HIGH_THRESHOLD:.0%})."
        )
    # Si es de confianza media.
    if confianza >= 0.60:
        # Retorna explicación indicando volatilidad por baja demanda.
        return (
            f"SKU con {obs} meses de historia: confianza media. La demanda de baja "
            f"magnitud eleva el error relativo; usar como referencia."
        )
    # Si es de confianza baja.
    return (
        f"SKU con historia limitada ({obs} meses) o demanda muy esporádica: "
        f"confianza baja, tratar la cifra como orientativa."
    )


# Función interna encargada de estructurar los datos y realizar la inferencia matemática usando el modelo XGBoost.
def _predict_one(req: PredictRequest) -> PredictResponse:
    # Obtiene el encoder.
    encoder = _bundle.get("encoder", {})
    # Obtiene las métricas.
    metrics = _bundle.get("metrics", {})
    # Obtiene el mapeo numérico de categorías de repuestos (label encoding).
    repuesto_map: dict = encoder.get("repuesto_map", {})
    # Obtiene la lista ordenada de variables requeridas por el modelo XGBoost.
    feature_cols: list = _bundle.get("feature_cols", ["codigo_enc", "mes", "anio", "km_enc"])

    # Codifica el código de repuesto a su valor entero correspondiente. Si es nuevo, le asigna -1.
    codigo_enc = repuesto_map.get(req.codigo_repuesto, -1)
    # Valida si el SKU fue visto durante el entrenamiento.
    repuesto_conocido = req.codigo_repuesto in repuesto_map
    # Si no se envía el año, asigna el valor por defecto configurado.
    anio = req.anio if req.anio is not None else encoder.get("anio_default", 2025)
    # Si no se envía el kilometraje, asigna el valor por defecto configurado.
    km = req.km if req.km is not None else encoder.get("km_default", 0.0)
    # Normaliza el kilometraje usando escala logarítmica (log(1 + x)) ya que el modelo se entrenó con datos escalados.
    km_enc = math.log1p(km)
    # Obtiene el valor por defecto para codificar tipos adicionales.
    tipo_enc = encoder.get("tipo_default", 0)

    # Obtiene la rotación histórica del SKU para utilizarla como variable de entrada (feature).
    profile = encoder.get("sku_profile", {})
    # Asigna la cantidad de observaciones históricas del SKU. Si no tiene, usa el valor de rotación por defecto.
    rotacion_enc = float(profile.get(req.codigo_repuesto, {}).get("obs_count", encoder.get("rotacion_default", 1)))

    # Construye el mapa mapeando las claves del JSON con sus valores normalizados y codificados.
    feature_values = {
        "codigo_enc": codigo_enc,
        "mes": req.mes,
        "anio": anio,
        "km_enc": km_enc,
        "tipo_enc": tipo_enc,
        "rotacion_enc": rotacion_enc,
    }
    # Genera la matriz numpy estructurando las variables en el orden exacto esperado por el modelo XGBoost.
    features = np.array([[feature_values.get(c, 0) for c in feature_cols]], dtype=float)

    # Realiza la inferencia llamando al método predict del objeto modelo de XGBoost, extrayendo el primer valor flotante obtenido.
    raw = float(_bundle["model"].predict(features)[0])
    # Redondea el resultado a 2 decimales, asegurando que nunca sea inferior a 0.0 (pues no existe demanda negativa).
    cantidad = max(0.0, round(raw, 2))

    # Calcula el nivel de confianza numérico y los meses de historia del SKU.
    confianza, obs = _compute_confidence(req.codigo_repuesto, cantidad)
    # Obtiene la etiqueta de confiabilidad.
    etiqueta = _label_for(confianza)

    # Instancia y retorna el objeto PredictResponse mapeando todas las propiedades.
    return PredictResponse(
        # SKU.
        codigo_repuesto=req.codigo_repuesto,
        # Mes.
        mes=req.mes,
        # Año.
        anio=anio,
        # Demanda sugerida.
        cantidad_estimada=cantidad,
        # Confianza.
        confianza=confianza,
        # Alta confiabilidad.
        alta_confiabilidad=confianza >= CONFIDENCE_HIGH_THRESHOLD,
        # Etiqueta.
        etiqueta_confianza=etiqueta,
        # Repuesto conocido.
        repuesto_conocido=repuesto_conocido,
        # Meses con historia.
        observaciones_historicas=obs,
        # MAE del modelo.
        mae_referencia=metrics.get("mae", 4.33),
        # Explicación estructurada.
        explicacion=_explain(confianza, obs, repuesto_conocido),
    )


# Define el endpoint GET de estado y salud del modelo de Machine Learning.
@router.get("/status", response_model=MLStatusResponse, summary="Estado y salud del modelo IA (RF-11)")
# Función controladora del estado del modelo.
def ml_status():
    # Si la variable global del bundle está vacía (modelo no cargado en RAM).
    if not _bundle:
        # Devuelve el estado indicando que el modelo no se encuentra cargado.
        return MLStatusResponse(modelo_cargado=False)
    # Extrae el encoder del modelo.
    encoder = _bundle.get("encoder", {})
    # Extrae las métricas globales del modelo.
    metrics = _bundle.get("metrics", {})
    # Retorna el estado detallado mapeando los atributos correspondientes.
    return MLStatusResponse(
        # Indicador activo.
        modelo_cargado=True,
        # Versión del bundle.
        version=_bundle.get("version"),
        # Conteo de SKUs mapeados.
        repuestos_conocidos=len(encoder.get("repuesto_map", {})),
        # Fecha de compilación del modelo.
        entrenado_en=_bundle.get("trained_at"),
        # Lista de variables.
        features=_bundle.get("feature_cols", []),
        # Mapea dinámicamente las métricas obtenidas contra los campos del bloque de métricas.
        metrics=MetricsBlock(**{k: metrics.get(k) for k in MetricsBlock.model_fields}),
    )


# Define el endpoint POST para solicitar predicciones de demanda del motor XGBoost.
@router.post("/predict", response_model=PredictResponse, summary="Predecir demanda con confianza real (RF-09/RF-10)")
# Función controladora de la predicción.
def predict(req: PredictRequest):
    # Si el modelo no se encuentra disponible o no está cargado en RAM.
    if not _bundle:
        # Lanza una excepción HTTP 503 Service Unavailable informando que falta cargar el modelo.
        raise HTTPException(
            # Código de error HTTP 503.
            status_code=503,
            # Mensaje detallado.
            detail="Modelo ML no disponible. Verifica que ml/model.pkl existe en el servidor (Railway).",
        )
    # Si está disponible, procesa e infiere la predicción llamando a la función auxiliar.
    return _predict_one(req)

