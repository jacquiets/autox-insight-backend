# Importa tipos de tipado estático: Tuple (tupla), List (lista), Dict (diccionario), Any (cualquier tipo) y Optional (opcional/nulo).
from typing import Tuple, List, Dict, Any, Optional
# Importa HTTPException y status de FastAPI para emitir respuestas de error controladas al cliente de la API.
from fastapi import HTTPException, status
# Importa Client desde la librería de Supabase para poder tipar el cliente inyectado.
from supabase import Client


# Define la función asíncrona encargada de obtener una lista de repuestos paginada y con filtros de búsqueda opcionales.
async def get_paginated_parts(
    # Recibe el cliente de Supabase para hacer consultas a la base de datos.
    supabase: Client,
    # Página actual que desea visualizar el cliente (1-based).
    page: int,
    # Tamaño o cantidad máxima de elementos a retornar por página.
    page_size: int,
    # Cadena de búsqueda opcional para filtrar los repuestos por texto.
    search: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    
    # Prepara la consulta inicial apuntando a la tabla 'repuesto'. Selecciona el código, descripción y marca de cada fila.
    # 'count="exact"' le pide a Supabase que devuelva la cantidad total exacta de registros que coinciden con los filtros.
    query = supabase.table("repuesto").select("c_repuesto, descripcion, marca", count="exact")

    # Si el usuario ha provisto un término de búsqueda (search).
    if search:
        # Crea el patrón de búsqueda agregando comodines '%' antes y después del término (equivalente a un "LIKE").
        search_term = f"%{search}%"
        # Define una condición OR para filtrar las filas donde coincida en alguna de las tres columnas (insensible a mayúsculas/minúsculas).
        or_filter = (
            # Coincidencia parcial con la columna c_repuesto.
            f"c_repuesto.ilike.{search_term},"
            # Coincidencia parcial con la columna descripcion.
            f"descripcion.ilike.{search_term},"
            # Coincidencia parcial con la columna marca.
            f"marca.ilike.{search_term}"
        )
        # Aplica el filtro OR en la consulta activa.
        query = query.or_(or_filter)

    # Calcula el índice de inicio del rango de filas a consultar (offset).
    start = (page - 1) * page_size
    # Calcula el índice final (inclusive) del rango de filas a consultar.
    end = start + page_size - 1
    # Aplica la paginación a la consulta usando el método 'range(inicio, fin)'.
    query = query.range(start, end)
    
    # Ordena los registros resultantes de manera alfabética ascendente por la columna c_repuesto.
    query = query.order("c_repuesto", desc=False)

    # Intenta ejecutar la consulta construida contra Supabase.
    try:
        # Ejecuta la consulta de forma síncrona/asíncrona y guarda el resultado.
        response = query.execute()
    # Si surge algún problema durante la conexión o ejecución de la consulta.
    except Exception as e:
        # Lanza un error HTTP 500 Interno del Servidor detallando la excepción.
        raise HTTPException(
            # Define el código 500.
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            # Mensaje con la traza del error ocurrida en la consulta.
            detail=f"Error al consultar el catálogo de repuestos: {str(e)}"
        )
        
    # Obtiene la cantidad total de registros que cumplen los criterios de la base de datos (despaginados).
    # Si response.count es None, asigna 0 por defecto.
    total_count = response.count if response.count is not None else 0
    # Devuelve la lista de repuestos y el conteo total como una tupla.
    return response.data, total_count

