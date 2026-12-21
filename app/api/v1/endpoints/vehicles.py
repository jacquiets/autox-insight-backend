# Importa el tipo List de typing para indicar listas de elementos.
from typing import List
# Importa APIRouter para crear el enrutador y Depends para inyectar dependencias de FastAPI.
from fastapi import APIRouter, Depends
# Importa la clase Client desde la librería de Supabase para poder tipar el cliente inyectado.
from supabase import Client

# Importa el ayudante para inyectar la conexión de Supabase en los endpoints.
from app.core.supabase import get_supabase
# Importa la dependencia que restringe el acceso al endpoint solo a usuarios autenticados.
from app.api.deps import get_current_user_token
# Importa el esquema de validación de datos para el listado resumido de marcas y modelos de vehículos.
from app.schemas.vehicles import VehicleBrandSummary
# Importa el servicio que consulta la vista de resumen de marcas y modelos en Supabase.
from app.services.vehicles import get_brands_summary

# Instancia el enrutador para agrupar todas las rutas asociadas a vehículos.
router = APIRouter()


# Define un endpoint GET para la ruta "/brands-summary", que devuelve una lista de objetos VehicleBrandSummary.
@router.get("/brands-summary", response_model=List[VehicleBrandSummary], summary="Resumen estadístico de marcas y modelos")
# Función controladora del endpoint de resumen de marcas y modelos.
async def get_brands_summary_endpoint(
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Inyecta la verificación de autenticación de usuario.
    token: str = Depends(get_current_user_token),
) -> List[VehicleBrandSummary]:
    # Llama al servicio get_brands_summary que consulta la vista SQL en Supabase.
    summary_data = await get_brands_summary(supabase)
    # Retorna la lista con los datos del resumen estadístico.
    return summary_data

