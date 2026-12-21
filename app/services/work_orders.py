# Importa el tipo 'date' para el manejo estandarizado de fechas en Python.
from datetime import date
# Importa tipos estáticos avanzados: Tuple (tupla), List (lista), Dict (diccionario), Any (cualquier tipo) y Optional (opcional/nulo).
from typing import Tuple, List, Dict, Any, Optional
# Importa HTTPException y status de FastAPI para lanzar y estructurar errores de API HTTP.
from fastapi import HTTPException, status
# Importa la clase Client desde la librería de Supabase para poder tipar el cliente.
from supabase import Client


# Define la función asíncrona encargada de obtener una lista de órdenes de trabajo con paginación y filtros variados.
async def get_paginated_work_orders(
    # Recibe el cliente de Supabase.
    supabase: Client,
    # Página actual seleccionada (1-based).
    page: int,
    # Límite máximo de elementos por página.
    page_size: int,
    # Término opcional para búsqueda global en texto.
    search: Optional[str] = None,
    # Filtro opcional por código de estado de la OT.
    c_estado: Optional[str] = None,
    # Filtro opcional por marca del vehículo.
    marca: Optional[str] = None,
    # Filtro opcional por descripción del tipo de orden de trabajo.
    tipo_ot_desc: Optional[str] = None,
    # Filtro opcional de rango de fecha: fecha inicial.
    fecha_inicio: Optional[date] = None,
    # Filtro opcional de rango de fecha: fecha final.
    fecha_fin: Optional[date] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    
    # Prepara el string de selección para la consulta en Supabase.
    # Define las columnas directas del modelo y establece relaciones secundarias para la tabla 'estado_ot' (con alias 'estado')
    # y la tabla 'auto' (con alias 'auto' usando !inner para permitir joins obligatorios en filtros).
    select_query = (
        "n_ot, fecha, km, rango_km, c_estado, tipo_ot_desc, requerimiento, dias_atencion, "
        "estado:estado_ot(c_estado, descripcion), "
        "auto:auto!inner(vin, placa, marca, modelo, anio_mod, tipo_transmision, tipo_combustible)"
    )

    # Inicializa el constructor de consultas apuntando a la tabla 'orden_trabajo'.
    # Activa 'count="exact"' para que PostgREST cuente todos los registros totales correspondientes a los filtros.
    query = supabase.table("orden_trabajo").select(select_query, count="exact")

    # Si se recibe el filtro por código de estado.
    if c_estado:
        # Aplica una comparación de igualdad estricta (eq) sobre el campo 'c_estado'.
        query = query.eq("c_estado", c_estado)
        
    # Si se recibe el filtro por descripción del tipo de orden de trabajo.
    if tipo_ot_desc:
        # Aplica un filtro ilike (búsqueda parcial insensible a mayúsculas/minúsculas) sobre 'tipo_ot_desc'.
        query = query.ilike("tipo_ot_desc", f"%{tipo_ot_desc}%")
        
    # Si se recibe el límite inferior de fecha de inicio.
    if fecha_inicio:
        # Aplica filtro Mayor o Igual Que (gte) convirtiendo el objeto fecha a formato ISO 8601 (YYYY-MM-DD).
        query = query.gte("fecha", fecha_inicio.isoformat())
        
    # Si se recibe el límite superior de fecha final.
    if fecha_fin:
        # Aplica filtro Menor o Igual Que (lte) convirtiendo la fecha a formato ISO 8601 (YYYY-MM-DD).
        query = query.lte("fecha", fecha_fin.isoformat())
        
    # Si se recibe el filtro por marca del vehículo.
    if marca:
        # Aplica una condición de igualdad (eq) sobre el campo marca de la relación embebida 'auto' ('auto.marca').
        query = query.eq("auto.marca", marca)

    # Si se ha provisto una palabra clave para búsqueda global.
    if search:
        # Define el término con comodines '%' alrededor.
        search_term = f"%{search}%"
        
        # Como no es posible cruzar filtros OR de distintas relaciones anidadas directamente en PostgREST de forma simple:
        # Primero hace una subconsulta en la tabla 'auto' para buscar vehículos que coincidan parcialmente por placa.
        try:
            # Selecciona los VINs de los autos que coincidan con el término en su columna 'placa'.
            auto_resp = supabase.table("auto").select("vin").ilike("placa", search_term).execute()
        # Si la consulta de autos falla.
        except Exception:
            # Establece la respuesta de autos a None.
            auto_resp = None
            
        # Define una lista de condiciones OR iniciales que se buscarán en la tabla principal 'orden_trabajo'.
        or_conditions = [
            # Búsqueda por número de orden de trabajo (n_ot).
            f"n_ot.ilike.{search_term}",
            # Búsqueda por código de chasis (vin) en la tabla principal.
            f"vin.ilike.{search_term}",
            # Búsqueda por requerimiento o reclamo reportado.
            f"requerimiento.ilike.{search_term}"
        ]
        
        # Si la subconsulta de autos devolvió vehículos que coincidían con la placa ingresada.
        if auto_resp and auto_resp.data:
            # Extrae la lista de VINs correspondientes a los autos encontrados.
            vins_matching = [item["vin"] for item in auto_resp.data]
            # Convierte la lista de VINs a una cadena separada por comas.
            vins_csv = ",".join(vins_matching)
            # Agrega al listado de condiciones OR que el VIN del registro esté incluido en ese grupo de vehículos.
            or_conditions.append(f"vin.in.({vins_csv})")
            
        # Aplica el filtro OR en bloque uniendo las condiciones con una coma.
        query = query.or_(",".join(or_conditions))

    # Calcula la posición inicial de fila (offset) para la página actual.
    start = (page - 1) * page_size
    # Calcula la posición final de fila (inclusive) para la página actual.
    end = start + page_size - 1
    # Aplica la paginación a la consulta usando el rango definido.
    query = query.range(start, end)
    
    # Ordena los resultados de manera descendente por la columna 'fecha' (los más recientes primero).
    # 'nullsfirst=False' garantiza que los registros sin fecha queden al final.
    query = query.order("fecha", desc=True, nullsfirst=False)

    # Intenta ejecutar la consulta final consolidada en Supabase.
    try:
        # Ejecuta la query.
        response = query.execute()
    # Si ocurre algún error de base de datos o conexión de red.
    except Exception as e:
        # Lanza un error HTTP 500 Interno del Servidor indicando el problema técnico.
        raise HTTPException(
            # Código HTTP 500.
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            # Detalle con el mensaje del error de base de datos.
            detail=f"Error al consultar la base de datos: {str(e)}"
        )
        
    # Obtiene el conteo exacto de todos los registros en base de datos. Si está nulo, asume 0.
    total_count = response.count if response.count is not None else 0
    # Devuelve los registros de la página actual y el conteo total como una tupla.
    return response.data, total_count


# Define la función asíncrona encargada de obtener la lista de repuestos utilizados en una orden de trabajo.
async def get_work_order_parts(
    # Recibe el cliente de Supabase.
    supabase: Client,
    # Número identificativo de la orden de trabajo (n_ot).
    n_ot: str
) -> List[Dict[str, Any]]:
    
    # Define la consulta de selección, trayendo columnas de la tabla de unión y la marca embebida de la tabla maestra 'repuesto'.
    select_query = (
        "id, producto_id, descripcion, cantidad, precio_unitario, total, c_moneda, "
        "repuesto:repuesto(marca)"
    )
    
    # Intenta consultar la base de datos Supabase.
    try:
        # Realiza la consulta a la tabla relacionadora 'ot_repuesto'.
        response = (
            # Selecciona la tabla de relación.
            supabase.table("ot_repuesto")
            # Pasa las columnas y relaciones de la consulta.
            .select(select_query)
            # Filtra por el número de la orden de trabajo (n_ot).
            .eq("n_ot", n_ot)
            # Ordena por el identificador único del detalle.
            .order("id")
            # Ejecuta la consulta.
            .execute()
        )
    # Si la consulta de base de datos falla.
    except Exception as e:
        # Lanza un error HTTP 500.
        raise HTTPException(
            # Código de error.
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            # Mensaje explicativo.
            detail=f"Error al consultar los repuestos de la OT: {str(e)}"
        )
        
    # Inicializa una lista vacía para aplanar el resultado estructurado.
    parts = []
    # Itera sobre cada registro obtenido de la tabla de detalles.
    for row in response.data:
        # Inicializa la variable de marca como vacía.
        marca_val = None
        # Verifica si el registro contiene la clave 'repuesto' y corresponde a un diccionario válido.
        if row.get("repuesto") and isinstance(row["repuesto"], dict):
            # Extrae la propiedad 'marca' del diccionario del repuesto de la tabla foránea.
            marca_val = row["repuesto"].get("marca")
            
        # Reestructura el diccionario aplanando la marca a un atributo del mismo nivel.
        part_data = {
            # Asigna el ID del registro.
            "id": row["id"],
            # Asigna el código del repuesto.
            "producto_id": row.get("producto_id"),
            # Asigna la descripción comercial del repuesto.
            "descripcion": row.get("descripcion"),
            # Asigna la marca extraída del join en el nivel superior.
            "marca": marca_val,
            # Asigna la cantidad física usada.
            "cantidad": row.get("cantidad"),
            # Asigna el precio unitario del repuesto.
            "precio_unitario": row.get("precio_unitario"),
            # Asigna el total pagado por ese repuesto.
            "total": row.get("total"),
            # Asigna el código de la moneda.
            "c_moneda": row.get("c_moneda"),
        }
        # Añade el diccionario formateado a la lista final de repuestos.
        parts.append(part_data)
        
    # Retorna la lista aplanada de repuestos de la orden de trabajo.
    return parts

