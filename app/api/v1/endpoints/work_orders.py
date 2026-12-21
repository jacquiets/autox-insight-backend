# Importa la librería math para operaciones de cálculo estándar (como redondear el número de páginas de la consulta).
import math
# Importa el tipo date para manejar fechas.
from datetime import date
# Importa tipos estáticos avanzados: List (lista) y Optional (opcional/nulo).
from typing import List, Optional

# Importa APIRouter, Depends y Query de FastAPI para definir rutas, inyectar dependencias y leer query strings de la URL.
from fastapi import APIRouter, Depends, Query
# Importa la clase Client desde la librería de Supabase para poder tipar de manera estática el cliente.
from supabase import Client

# Importa la dependencia para inyectar el cliente estándar de Supabase.
from app.core.supabase import get_supabase
# Importa la dependencia que restringe el acceso al endpoint solo a usuarios autenticados.
from app.api.deps import get_current_user_token
# Importa los esquemas de respuesta y metadatos de validación para las órdenes de trabajo y sus repuestos asociados.
from app.schemas.work_orders import WorkOrderListResponse, WorkOrderMetadata, WorkOrderPart
# Importa las funciones del servicio que ejecutan las consultas de órdenes de trabajo y repuestos en la BD.
from app.services.work_orders import get_paginated_work_orders, get_work_order_parts

# Instancia el enrutador para agrupar todas las rutas asociadas a órdenes de trabajo.
router = APIRouter()


# Define un endpoint GET para la raíz de la ruta ("/"), devolviendo una estructura WorkOrderListResponse.
@router.get("", response_model=WorkOrderListResponse, summary="Listar Órdenes de Trabajo")
# Función controladora del listado de órdenes de trabajo.
async def list_work_orders(
    # Parámetro URL de página (por defecto 1, debe ser mayor o igual a 1).
    page: int = Query(1, ge=1, description="Número de página para la paginación"),
    # Parámetro URL de registros por página (por defecto 10, máximo 100).
    page_size: int = Query(10, ge=1, le=100, description="Cantidad de registros por página"),
    # Parámetro URL de término de búsqueda de texto global opcional.
    search: Optional[str] = Query(None, description="Búsqueda global (n_ot, placa, vin, requerimiento)"),
    # Parámetro URL opcional para filtrar exactamente por código de estado.
    c_estado: Optional[str] = Query(None, description="Filtro exacto por código de estado"),
    # Parámetro URL opcional para filtrar exactamente por la marca del vehículo.
    marca: Optional[str] = Query(None, description="Filtro exacto por marca de vehículo"),
    # Parámetro URL opcional para filtrar parcialmente por el tipo de orden.
    tipo_ot_desc: Optional[str] = Query(None, description="Filtro parcial por tipo de orden"),
    # Parámetro URL opcional para filtrar por fecha de inicio (formato YYYY-MM-DD).
    fecha_inicio: Optional[date] = Query(None, description="Fecha de inicio (YYYY-MM-DD)"),
    # Parámetro URL opcional para filtrar por fecha de fin (formato YYYY-MM-DD).
    fecha_fin: Optional[date] = Query(None, description="Fecha de fin (YYYY-MM-DD)"),
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Inyecta la verificación de autenticación de usuario.
    token: str = Depends(get_current_user_token),
) -> WorkOrderListResponse:
    
    # Llama al servicio get_paginated_work_orders que consulta la base de datos aplicando los filtros y la paginación.
    data, total_records = await get_paginated_work_orders(
        # Cliente.
        supabase=supabase,
        # Página.
        page=page,
        # Tamaño.
        page_size=page_size,
        # Búsqueda global.
        search=search,
        # Estado.
        c_estado=c_estado,
        # Marca.
        marca=marca,
        # Tipo.
        tipo_ot_desc=tipo_ot_desc,
        # Fecha inicio.
        fecha_inicio=fecha_inicio,
        # Fecha fin.
        fecha_fin=fecha_fin,
    )

    # Calcula el número total de páginas redondeando hacia arriba. Si no hay registros, asigna 1.
    total_pages = math.ceil(total_records / page_size) if total_records > 0 else 1

    # Instancia el esquema WorkOrderMetadata para estructurar la paginación de la respuesta.
    metadata = WorkOrderMetadata(
        # Cantidad total.
        total_records=total_records,
        # Página actual.
        current_page=page,
        # Tamaño.
        page_size=page_size,
        # Total de páginas.
        total_pages=total_pages
    )

    # Retorna la respuesta final conformada por la metadata y la lista de registros de órdenes de trabajo.
    return WorkOrderListResponse(
        # Metadata.
        metadata=metadata,
        # Registros.
        data=data
    )


# Define un endpoint GET para la ruta con parámetro dinámico "/{n_ot}/parts", devolviendo una lista de objetos WorkOrderPart.
@router.get("/{n_ot}/parts", response_model=List[WorkOrderPart], summary="Repuestos de una Orden de Trabajo")
# Función controladora del detalle de repuestos de una orden.
async def list_work_order_parts(
    # Parámetro dinámico en la ruta URL representando el número de la orden de trabajo.
    n_ot: str,
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Inyecta la verificación de autenticación de usuario.
    token: str = Depends(get_current_user_token),
) -> List[WorkOrderPart]:
    # Llama al servicio get_work_order_parts que busca los repuestos asociados a la OT en la base de datos.
    parts = await get_work_order_parts(supabase, n_ot)
    # Retorna la lista de repuestos.
    return parts

