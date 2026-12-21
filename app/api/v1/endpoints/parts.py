# Importa la librería math para operaciones matemáticas estándar (usado para redondear hacia arriba el número de páginas).
import math
# Importa el tipo estático Optional para indicar parámetros opcionales.
from typing import Optional
# Importa APIRouter (agrupador de rutas), Depends (inyector de dependencias) y Query (parámetros de consulta url) de FastAPI.
from fastapi import APIRouter, Depends, Query
# Importa la clase Client desde la librería de Supabase para poder tipar de manera estática el cliente.
from supabase import Client

# Importa el ayudante para inyectar la conexión de Supabase en los endpoints.
from app.core.supabase import get_supabase
# Importa la dependencia de seguridad que restringe el acceso solo a usuarios con JWT activo.
from app.api.deps import get_current_user_token
# Importa los esquemas de validación de datos para la respuesta (PartListResponse) y sus metadatos (PartMetadata).
from app.schemas.parts import PartListResponse, PartMetadata
# Importa el servicio que contiene la lógica de negocio para paginar y buscar repuestos en Supabase.
from app.services.parts import get_paginated_parts

# Instancia el enrutador para agrupar todas las rutas asociadas a repuestos.
router = APIRouter()


# Define un endpoint GET en la raíz de la ruta ("/"), devolviendo una estructura PartListResponse.
@router.get("", response_model=PartListResponse, summary="Catálogo Maestro de Repuestos")
# Función controladora del listado de repuestos.
async def list_parts(
    # Parámetro URL de página (por defecto 1, debe ser mayor o igual a 1).
    page: int = Query(1, ge=1, description="Número de página para la paginación"),
    # Parámetro URL de registros por página (por defecto 10, máximo 100).
    page_size: int = Query(10, ge=1, le=100, description="Cantidad de registros por página"),
    # Parámetro URL de término de búsqueda de texto global opcional.
    search: Optional[str] = Query(None, description="Búsqueda global (c_repuesto, descripcion, marca)"),
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Inyecta la dependencia que valida que el usuario esté autenticado.
    token: str = Depends(get_current_user_token),
) -> PartListResponse:
    
    # Llama al servicio get_paginated_parts que consulta la base de datos aplicando filtros de búsqueda y paginación.
    data, total_records = await get_paginated_parts(
        # Cliente.
        supabase=supabase,
        # Página actual.
        page=page,
        # Registros por página.
        page_size=page_size,
        # Filtro de búsqueda.
        search=search,
    )

    # Calcula la cantidad total de páginas redondeando hacia arriba mediante math.ceil. Si no hay registros, asigna 1.
    total_pages = math.ceil(total_records / page_size) if total_records > 0 else 1

    # Instancia el esquema PartMetadata mapeando los metadatos de paginación calculados.
    metadata = PartMetadata(
        # Total de registros en la BD.
        total_records=total_records,
        # Página actual.
        current_page=page,
        # Tamaño de página.
        page_size=page_size,
        # Total de páginas resultantes.
        total_pages=total_pages
    )

    # Retorna la respuesta final conformada por la metadata de paginación y la lista de repuestos.
    return PartListResponse(
        # Metadata.
        metadata=metadata,
        # Lista de repuestos.
        data=data
    )

