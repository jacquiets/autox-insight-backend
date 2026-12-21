# Importa tipos estáticos avanzados: List (lista) y Dict (diccionario), además de Any.
from typing import List, Dict, Any
# Importa HTTPException y status desde FastAPI para lanzar y formatear errores de red/servidor.
from fastapi import HTTPException, status
# Importa la clase Client desde la librería de Supabase para poder tipar el cliente inyectado.
from supabase import Client


# Define la función asíncrona encargada de obtener el resumen agrupado de marcas y modelos de vehículos.
async def get_brands_summary(supabase: Client) -> List[Dict[str, Any]]:
    # Intenta consultar la vista de base de datos correspondiente en Supabase.
    try:
        # Hace la consulta sobre la vista 'vw_brands_summary' que ya tiene el agrupamiento (GROUP BY) calculado.
        response = (
            # Selecciona la tabla (o vista) 'vw_brands_summary'.
            supabase.table("vw_brands_summary")
            # Selecciona todas las columnas disponibles (*).
            .select("*")
            # Ordena los registros resultantes de mayor a menor según la cantidad de vehículos agrupados.
            .order("cantidad_vehiculos", desc=True)
            # Ejecuta la consulta de manera síncrona/asíncrona.
            .execute()
        )
        # Retorna el listado de diccionarios con el resumen de marcas y modelos.
        return response.data
    # Captura cualquier excepción surgida durante la consulta.
    except Exception as e:
        # Lanza una excepción HTTP 500 Interna del Servidor detallando la falla.
        raise HTTPException(
            # Código de error HTTP 500.
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            # Detalle con el mensaje explicativo.
            detail=f"Error al consultar el resumen estadístico de vehículos: {str(e)}"
        )

