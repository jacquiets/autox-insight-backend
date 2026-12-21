# Importa el módulo logging para registrar eventos y errores en la consola/servidor.
import logging
# Importa sys para manipular el PATH de importación y permitir cargar módulos del directorio /ml.
import sys
# Importa Path para manejar las rutas de archivos de forma multiplataforma.
from pathlib import Path
# Importa el tipo estático Optional para indicar parámetros opcionales.
from typing import Optional

# Importa APIRouter, Depends y HTTPException de FastAPI para construir rutas, inyectar dependencias y reportar errores HTTP.
from fastapi import APIRouter, Depends, HTTPException
# Importa BaseModel y Field desde Pydantic para la estructura de validación de datos.
from pydantic import BaseModel, Field
# Importa run_in_threadpool para ejecutar código síncrono bloqueante en un hilo secundario sin pausar el event-loop asíncrono.
from starlette.concurrency import run_in_threadpool

# Importa la dependencia para verificar el token de sesión del usuario.
from app.api.deps import get_current_user_token
# Importa la función de recarga en caliente del modelo desde el endpoint/controlador de ML.
from app.api.v1.endpoints.ml import reload_model

# Instancia un logger con el nombre del módulo actual para registrar eventos y depurar la aplicación.
log = logging.getLogger(__name__)
# Instancia el enrutador para agrupar todas las rutas de reentrenamiento.
router = APIRouter()

# Define la ruta absoluta al directorio de Machine Learning (subiendo 5 niveles desde este archivo).
_ML_DIR = Path(__file__).resolve().parents[4] / "ml"
# Si la ruta del módulo de ML no está en el PATH de búsqueda de Python.
if str(_ML_DIR) not in sys.path:
    # Inserta la ruta al principio de sys.path para habilitar la importación de scripts como ml/train.py.
    sys.path.insert(0, str(_ML_DIR))


# Esquema que valida la estructura del JSON enviado para solicitar el reentrenamiento.
class RetrainRequest(BaseModel):
    # Campo booleano opcional (por defecto False) para definir si se debe ejecutar el ETL antes del entrenamiento.
    correr_etl: bool = Field(
        False,
        description="Si es True, regenera demanda_mensual.csv desde Supabase antes de entrenar.",
    )
    # Campo booleano opcional (por defecto False) para forzar la puesta en producción del modelo ignorando la calidad.
    forzar_promocion: bool = Field(
        False,
        description="Si es True, promueve el modelo aunque no pase el gate de wMAPE (usar con cuidado).",
    )


# Esquema de respuesta con información del resultado del reentrenamiento.
class RetrainResponse(BaseModel):
    # Indica si el nuevo modelo de IA reemplazó al anterior.
    promovido: bool = Field(..., description="True si el nuevo model.pkl reemplazó al vigente")
    # Indica si se forzó la promoción a producción.
    forzado: bool
    # Versión del modelo resultante del entrenamiento.
    version: str
    # Marca de tiempo de cuándo finalizó el entrenamiento.
    entrenado_en: str
    # Cantidad total de repuestos codificados que aprendió el modelo.
    repuestos_conocidos: int
    # Indica si el servidor recargó el modelo exitosamente en caliente en su memoria RAM.
    modelo_recargado: bool = Field(..., description="True si el modelo se recargó en RAM tras promover")
    # Diccionario con las métricas finales obtenidas durante la validación del entrenamiento.
    metrics: dict
    # Mensaje didáctico de salida para el cliente.
    mensaje: str


# Función que ejecuta el proceso ETL de extracción y limpieza de datos si el cliente lo solicitó.
def _run_etl_if_needed(correr_etl: bool) -> Optional[str]:
    # Si correr_etl es falso, no hace nada.
    if not correr_etl:
        # Retorna None.
        return None
    # Intenta importar y ejecutar el script del ETL.
    try:
        # Importa dinámicamente el script etl_from_supabase.
        import etl.etl_from_supabase as etl
        # Ejecuta la función principal del ETL que descarga los datos de Supabase y genera demanda_mensual.csv.
        etl.main()
        # Retorna mensaje confirmando el éxito de la tarea.
        return "ETL ejecutado: demanda_mensual.csv regenerado desde Supabase."
    # Si el ETL falla por error de base de datos o conexión de red.
    except Exception as e:
        # Registra el error en los logs del servidor.
        log.error(f"Fallo el ETL: {e}")
        # Lanza un error HTTP 500 informando el fallo del ETL previo al entrenamiento.
        raise HTTPException(
            # Código de error.
            status_code=500,
            # Detalle descriptivo.
            detail=f"El ETL falló antes del reentrenamiento: {e}",
        )


# Función que ejecuta el reentrenamiento y valida la calidad.
def _do_retrain(correr_etl: bool, forzar: bool) -> dict:
    # Llama a la función del ETL en caso de que esté habilitada la bandera de entrada.
    etl_msg = _run_etl_if_needed(correr_etl)

    # Importa el script de entrenamiento ml/train.py.
    import train
    # Ejecuta el entrenamiento pasándole la bandera force.
    result = train.run(force=forzar)

    # Agrega el mensaje informativo del ETL a los resultados del entrenamiento.
    result["_etl_msg"] = etl_msg
    # Retorna el diccionario con los resultados del entrenamiento.
    return result


# Función que sube el modelo entrenado exitosamente a Supabase Storage para que Railway u otros servidores lo descarguen al iniciar.
def _upload_model_to_storage() -> None:
    # Importa httpx para la petición HTTP.
    import httpx
    # Importa las configuraciones de conexión a Supabase.
    from app.core.config import settings
    # Importa la ruta absoluta del modelo.
    from app.api.v1.endpoints.ml import _MODEL_PATH
    # Si el archivo local del modelo no existe físicamente.
    if not _MODEL_PATH.exists():
        # Registra un warning y cancela la subida.
        log.warning("No se encontro model.pkl local para subir.")
        # Termina la ejecución.
        return
    # Registra en logs el inicio de la subida a Supabase.
    log.info("Subiendo model.pkl actualizado a Supabase Storage...")
    # Intenta realizar la carga del archivo.
    try:
        # Abre el archivo en modo lectura binaria.
        with open(_MODEL_PATH, "rb") as f:
            # Lee el contenido del archivo en memoria.
            data = f.read()
        # Construye las cabeceras de autorización de Supabase.
        headers = {
            "Authorization": f"Bearer {settings.SUPABASE_KEY}",
            "apikey": settings.SUPABASE_KEY,
            "Content-Type": "application/octet-stream"
        }
        # Envía la petición PUT para sobrescribir o crear el archivo del modelo en el storage.
        resp = httpx.put(
            f"{settings.SUPABASE_URL}/storage/v1/object/modelos-ia/model-v4.pkl",
            headers=headers,
            content=data,
            timeout=30
        )
        # Si la petición PUT no es exitosa (por ejemplo, si el archivo aún no existe y el endpoint requiere POST).
        if resp.status_code != 200:
            # Intenta subirlo mediante el método POST.
            resp = httpx.post(
                f"{settings.SUPABASE_URL}/storage/v1/object/modelos-ia/model-v4.pkl",
                headers=headers,
                content=data,
                timeout=30
            )
        # Lanza una excepción si hay códigos de error HTTP.
        resp.raise_for_status()
        # Registra en logs el éxito del proceso.
        log.info(f"Modelo subido exitosamente a Supabase Storage ({len(data)} bytes)")
    # Si la subida falla por conexión o permisos de Supabase.
    except Exception as e:
        # Registra un warning.
        log.warning(f"No se pudo subir modelo a Storage: {e}")


# Define el endpoint POST para activar el reentrenamiento del modelo.
@router.post("/retrain", response_model=RetrainResponse, summary="Reentrenar el modelo IA (RF-15)")
# Función controladora del reentrenamiento.
async def retrain_model(
    # Valida el JSON con el esquema RetrainRequest.
    req: RetrainRequest,
    # Requiere inyección del token de usuario para validar permisos y seguridad.
    token: str = Depends(get_current_user_token),
):
    # Intenta correr el entrenamiento en un hilo aparte para no congelar la API.
    try:
        # Llama a run_in_threadpool pasando la función _do_retrain y sus argumentos.
        result = await run_in_threadpool(_do_retrain, req.correr_etl, req.forzar_promocion)
    # Si se levantó un error HTTP.
    except HTTPException:
        # Relanza la excepción.
        raise
    # Si ocurre cualquier otro fallo en la ejecución del entrenamiento.
    except Exception as e:
        # Registra la traza del error en la consola.
        log.exception("Error durante el reentrenamiento")
        # Lanza un error HTTP 500.
        raise HTTPException(status_code=500, detail=f"Error durante el reentrenamiento: {e}")

    # Valida si el nuevo modelo de IA fue promovido a producción.
    promovido = bool(result.get("promoted"))
    # Inicializa el flag de recarga como falso.
    recargado = False
    # Si el modelo fue promovido (superó el gate de calidad).
    if promovido:
        # Recarga el modelo en caliente en RAM (hot-reload).
        reload_model()
        # Marca el flag de recargado como True.
        recargado = True
        # Intenta subir el modelo actualizado al storage remoto de Supabase.
        try:
            # Sube el archivo.
            _upload_model_to_storage()
        # Si falla la subida.
        except Exception as e:
            # Registra un warning en logs.
            log.warning(f"Error subiendo modelo tras reentrenamiento: {e}")

    # Extrae las métricas del reentrenamiento.
    metrics = result.get("metrics", {})
    # Extrae el wMAPE del nuevo modelo.
    wmape = metrics.get("wmape")
    # Extrae el umbral máximo de wMAPE tolerado (calidad).
    gate = metrics.get("wmape_gate")

    # Si se promovió el modelo.
    if promovido:
        # Redacta un mensaje de éxito.
        mensaje = f"✅ Modelo promovido a producción (wMAPE {wmape}% ≤ gate {gate}%) y recargado en RAM."
    # Si no se promovió porque su porcentaje de error es superior al umbral establecido.
    else:
        # Redacta un mensaje informativo del descarte por falta de calidad.
        mensaje = (
            f"⛔ El nuevo modelo NO pasó el gate de calidad (wMAPE {wmape}% > gate {gate}%). "
            f"El modelo vigente se conserva intacto."
        )
    # Si hubo un mensaje resultante del ETL previo.
    if result.get("_etl_msg"):
        # Concatena el mensaje de ETL con el de calidad del modelo.
        mensaje = result["_etl_msg"] + " " + mensaje

    # Retorna la respuesta estructurada con el esquema RetrainResponse.
    return RetrainResponse(
        # Promovido.
        promovido=promovido,
        # Forzado.
        forzado=bool(result.get("forced")),
        # Versión del modelo.
        version=result.get("version", "?"),
        # Fecha de entrenamiento.
        entrenado_en=result.get("trained_at", ""),
        # Cantidad de SKUs aprendidos.
        repuestos_conocidos=int(result.get("known_parts", 0)),
        # Modelo recargado en RAM.
        modelo_recargado=recargado,
        # Métricas de validación.
        metrics=metrics,
        # Mensaje didáctico de salida.
        mensaje=mensaje,
    )

