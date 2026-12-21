# Importa tipos de tipado estático avanzados: List (lista) y Optional (opcional/nulo).
from typing import List, Optional

# Importa APIRouter (enrutador), Depends (inyección de dependencias) y Query (parámetros de URL) de FastAPI.
from fastapi import APIRouter, Depends, Query
# Importa BaseModel (esquema de datos) y Field (metadatos de atributos) de Pydantic.
from pydantic import BaseModel, Field
# Importa la clase Client desde la librería de Supabase para poder tipar el cliente.
from supabase import Client

# Importa la dependencia para inyectar el cliente estándar de Supabase.
from app.core.supabase import get_supabase
# Importa la dependencia que restringe el acceso al endpoint solo a usuarios autenticados.
from app.api.deps import get_current_user_token
# Importa las funciones del servicio que construyen las propuestas de compra y las guardan en la BD.
from app.services.purchase_orders import (
    build_smart_purchase_proposals,
    persist_purchase_order,
)

# Instancia el enrutador para agrupar todas las rutas asociadas a órdenes de compra.
router = APIRouter()


# Esquema que representa una propuesta de compra individual recomendada por la IA.
class PurchaseProposal(BaseModel):
    # Código del repuesto.
    codigo_repuesto: str
    # Descripción comercial opcional del repuesto.
    descripcion: Optional[str] = None
    # Marca del fabricante del repuesto.
    marca: Optional[str] = None
    # Stock actual disponible físicamente.
    stock_actual: float
    # Stock mínimo de seguridad.
    stock_minimo: float
    # Stock máximo óptimo configurado.
    stock_maximo: float
    # Demanda proyectada por el modelo XGBoost para el período.
    demanda_ia: float = Field(..., description="Demanda proyectada por el modelo XGBoost")
    # Déficit calculado entre la demanda de la IA y el stock físico actual.
    deficit: float = Field(..., description="max(0, demanda_ia − stock_actual)")
    # Cantidad sugerida de repuestos a comprar.
    compra_sugerida: float
    # Nivel de confianza numérico de la estimación (0.0 a 1.0).
    confianza_ia: float
    # Etiqueta cualitativa del nivel de confianza.
    etiqueta_confianza: str
    # Indica si el SKU fue visto durante el entrenamiento del modelo.
    repuesto_conocido: bool
    # Flag que indica si el repuesto está en quiebre de stock.
    en_quiebre: bool


# Esquema que define la respuesta al solicitar sugerencias de órdenes de compra.
class SuggestionsResponse(BaseModel):
    # Diccionario con el resumen consolidado de compras.
    resumen: dict
    # Lista de propuestas individuales recomendadas por el algoritmo.
    propuestas: List[PurchaseProposal]


# Esquema que representa un repuesto individual a comprar en el POST de generación.
class GenerateItem(BaseModel):
    # Código único del repuesto.
    codigo_repuesto: str
    # Cantidad física a adquirir. Debe ser mayor a 0 estrictamente.
    compra_sugerida: float = Field(..., gt=0)


# Esquema que valida la petición para persistir una Orden de Compra inteligente.
class GenerateRequest(BaseModel):
    # Lista con al menos un repuesto a incluir en la orden de compra.
    items: List[GenerateItem] = Field(..., min_length=1)
    # Observación opcional escrita por el usuario.
    observacion: Optional[str] = None


# Esquema que define la respuesta tras persistir de manera exitosa la Orden de Compra.
class GenerateResponse(BaseModel):
    # Código o número correlativo único asignado a la Orden de Compra creada.
    n_oc: str
    # Cantidad total de registros insertados en el detalle.
    items_insertados: int
    # Detalle en bruto de las filas guardadas en la base de datos.
    detalle: list
    # Mensaje didáctico de éxito del proceso.
    mensaje: str


# Define el endpoint GET para obtener las sugerencias de órdenes de compra basadas en el modelo de IA.
@router.get("/suggestions", response_model=SuggestionsResponse, summary="Sugerencias de OC por IA (RF-12)")
# Función controladora de las sugerencias de compra.
async def get_suggestions(
    # Mes de predicción requerido (1 a 12).
    mes: int = Query(..., ge=1, le=12, description="Mes objetivo de la predicción"),
    # Año de predicción opcional.
    anio: Optional[int] = Query(None, description="Año objetivo (opcional)"),
    # Kilometraje promedio de la flota opcional.
    km: Optional[float] = Query(None, ge=0, description="Kilometraje promedio de la flota"),
    # Booleano (por defecto True) para indicar si solo se sugieren repuestos en quiebre.
    solo_quiebres: bool = Query(True, description="Solo repuestos en riesgo de quiebre"),
    # Límite máximo de resultados (por defecto 50, máximo 200).
    limite: int = Query(50, ge=1, le=200, description="Máximo de propuestas a devolver"),
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Inyecta la verificación del JWT del usuario.
    token: str = Depends(get_current_user_token),
):
    # Llama al servicio build_smart_purchase_proposals para realizar los cálculos cruzando stock e IA y retorna el resultado.
    return await build_smart_purchase_proposals(
        # Cliente.
        supabase=supabase,
        # Mes.
        mes=mes,
        # Año.
        anio=anio,
        # Kilometraje.
        km=km,
        # Quiebres.
        solo_quiebres=solo_quiebres,
        # Límite.
        limite=limite,
    )


# Define el endpoint POST para generar y guardar físicamente la Orden de Compra en Supabase.
@router.post("/generate", response_model=GenerateResponse, summary="Generar OC inteligente (RF-12)")
# Función controladora del registro de la Orden de Compra.
async def generate_purchase_order(
    # Valida el cuerpo JSON de entrada con el esquema GenerateRequest.
    req: GenerateRequest,
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Inyecta la dependencia de seguridad.
    token: str = Depends(get_current_user_token),
):
    # Llama al servicio persist_purchase_order para guardar las líneas de detalle con origen IA y retorna el resultado.
    return await persist_purchase_order(
        # Cliente.
        supabase=supabase,
        # Convierte los ítems de Pydantic a una lista de diccionarios planos (usando model_dump).
        items=[item.model_dump() for item in req.items],
        # Observación.
        observacion=req.observacion,
    )

