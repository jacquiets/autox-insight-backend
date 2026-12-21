# Importa el módulo de logging para poder registrar eventos, advertencias y errores en la consola/servidor.
import logging
# Importa la librería uuid para generar identificadores únicos universales (para los números de órdenes de compra).
import uuid
# Importa datetime y timezone para manejar marcas de tiempo asociadas a la creación de registros.
from datetime import datetime, timezone
# Importa tipos estáticos avanzados: Any, Dict (diccionario), List (lista) y Optional (opcional/nulo).
from typing import Any, Dict, List, Optional

# Importa HTTPException para lanzar excepciones HTTP controladas y status para códigos HTTP estándar en FastAPI.
from fastapi import HTTPException, status
# Importa la clase Client desde la librería oficial de Supabase.
from supabase import Client

# Importa el esquema PredictRequest, la función predictiva interna _predict_one y el modelo _bundle desde el controlador de ML.
from app.api.v1.endpoints.ml import PredictRequest, _predict_one, _bundle

# Instancia un logger con el nombre del módulo actual para registrar eventos y depurar la aplicación.
log = logging.getLogger(__name__)


# Define la función interna auxiliar para invocar las predicciones de demanda del modelo de IA para un repuesto específico.
def _predict_demanda(codigo: str, mes: int, anio: Optional[int], km: Optional[float]) -> Dict[str, Any]:
    # Verifica si el paquete del modelo XGBoost no está cargado/disponible en RAM.
    if not _bundle:
        # En caso de degradación (modelo ausente), retorna predicción vacía con demanda 0 y confianza 0.
        return {"cantidad": 0.0, "confianza": 0.0, "etiqueta": "Modelo no disponible", "conocido": False}
    # Invoca a la predicción pasándole un objeto estructurado PredictRequest con los parámetros de entrada.
    pred = _predict_one(PredictRequest(codigo_repuesto=codigo, mes=mes, anio=anio, km=km))
    # Retorna un diccionario normalizado con la cantidad estimada, confianza del modelo, etiqueta y si es un SKU conocido.
    return {
        # Cantidad estimada de demanda de repuestos.
        "cantidad": pred.cantidad_estimada,
        # Nivel de confianza numérico de la estimación.
        "confianza": pred.confianza,
        # Etiqueta de confianza (ejemplo: "Alta", "Baja").
        "etiqueta": pred.etiqueta_confianza,
        # Booleano que define si el repuesto fue visto durante el entrenamiento.
        "conocido": pred.repuesto_conocido,
    }


# Define la función principal asíncrona para construir propuestas de órdenes de compra inteligentes cruzando stock e IA.
async def build_smart_purchase_proposals(
    # Recibe el cliente inyectado de Supabase.
    supabase: Client,
    # Mes objetivo para el que se proyecta la demanda.
    mes: int,
    # Año objetivo para la predicción, opcional.
    anio: Optional[int],
    # Kilometraje promedio proyectado opcional.
    km: Optional[float],
    # Si es True, solo filtra y devuelve repuestos que están en peligro de desabastecimiento.
    solo_quiebres: bool,
    # Cantidad límite máxima de propuestas a retornar.
    limite: int,
) -> Dict[str, Any]:
    # Intenta consultar la base de datos para obtener los datos de stock y repuestos.
    try:
        # Obtiene la lista de stock con código de repuesto, stock actual, mínimos y máximos de la tabla stock.
        stock_resp = supabase.table("stock").select("c_repuesto, stock, stock_minimo, stock_maximo").execute()
        # Obtiene el catálogo de repuestos con código, descripción y marca de la tabla repuesto.
        rep_resp = supabase.table("repuesto").select("c_repuesto, descripcion, marca").execute()
    # Captura cualquier fallo de base de datos o conexión de red.
    except Exception as e:
        # Lanza un error HTTP 500 informando la falla al consultar el stock o catálogo de repuestos.
        raise HTTPException(
            # Estado HTTP 500.
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            # Detalle del error de base de datos.
            detail=f"Error al consultar stock o repuestos: {e}",
        )

    # Crea un diccionario / mapa de repuestos indexando por 'c_repuesto' en O(1) para búsquedas instantáneas y eficientes.
    repuestos_map = {r["c_repuesto"].strip() if isinstance(r.get("c_repuesto"), str) else r.get("c_repuesto"): r for r in (rep_resp.data or []) if r.get("c_repuesto")}

    # Inicializa una lista vacía para almacenar las propuestas generadas.
    proposals: List[Dict[str, Any]] = []
    # Itera sobre cada registro de stock devuelto por Supabase.
    for row in stock_resp.data or []:
        # Obtiene el código del repuesto de la fila actual de stock.
        codigo = row.get("c_repuesto")
        # Si el código de repuesto está vacío, salta al siguiente registro.
        if not codigo:
            # Salta la iteración.
            continue
        
        # Limpia y normaliza el código eliminando espacios en blanco para evitar problemas de matching.
        codigo_key = codigo.strip() if isinstance(codigo, str) else codigo

        # Lee y convierte el stock físico actual a número flotante. Si está nulo, asume 0.
        stock_actual = float(row.get("stock") or 0)
        # Lee y convierte el límite mínimo de stock establecido. Si está nulo, asume 0.
        stock_min = float(row.get("stock_minimo") or 0)
        # Lee y convierte el límite máximo de stock establecido. Si está nulo, asume 0.
        stock_max = float(row.get("stock_maximo") or 0)
        
        # Busca los metadatos descriptivos del repuesto actual en el mapa indexado previamente.
        rep = repuestos_map.get(codigo_key) or {}
        # Obtiene la descripción textual del repuesto.
        descripcion = rep.get("descripcion")
        # Obtiene la marca del fabricante del repuesto.
        marca = rep.get("marca")

        # Llama a la función predictiva interna para calcular la demanda futura de este repuesto mediante IA.
        pred = _predict_demanda(codigo, mes, anio, km)
        # Extrae la cantidad predicha por el modelo de IA.
        demanda_ia = pred["cantidad"]

        # Calcula el déficit proyectado: diferencia entre la demanda predicha y el stock físico disponible (mínimo 0).
        deficit = max(0.0, round(demanda_ia - stock_actual, 2))

        # Si hay stock máximo definido, la cantidad sugerida de compra busca alcanzar dicho objetivo.
        if stock_max > 0:
            # Apunta al mayor valor entre el stock máximo o la demanda esperada por IA.
            objetivo = max(stock_max, demanda_ia)
            # La compra sugerida es lo requerido para alcanzar el objetivo restándole lo que ya tenemos en stock físico.
            compra_sugerida = max(0.0, round(objetivo - stock_actual, 2))
        # Si no hay stock máximo definido.
        else:
            # La compra sugerida simplemente equivale al déficit de la demanda proyectada por la IA.
            compra_sugerida = deficit

        # Determina si el repuesto está en quiebre de stock (físico inferior a demanda IA, o inferior al stock mínimo configurado).
        en_quiebre = stock_actual < demanda_ia or (stock_min > 0 and stock_actual <= stock_min)

        # Si el filtro 'solo_quiebres' está activado y el repuesto no califica en quiebre, se descarta.
        if solo_quiebres and not en_quiebre:
            # Salta la iteración.
            continue
        # Si la compra sugerida es 0 o menor y se pidieron solo quiebres, se descarta para evitar registros vacíos.
        if compra_sugerida <= 0 and solo_quiebres:
            # Salta la iteración.
            continue

        # Agrega la propuesta a la lista final de resultados estructurados.
        proposals.append({
            # Código identificador del repuesto.
            "codigo_repuesto": codigo,
            # Descripción comercial del repuesto.
            "descripcion": descripcion,
            # Marca del fabricante.
            "marca": marca,
            # Cantidad actual disponible físicamente en almacén.
            "stock_actual": stock_actual,
            # Nivel mínimo de alerta de stock.
            "stock_minimo": stock_min,
            # Nivel máximo óptimo de stock.
            "stock_maximo": stock_max,
            # Cantidad de consumo predicha por el algoritmo XGBoost.
            "demanda_ia": demanda_ia,
            # Déficit matemático calculado (Demanda - Stock).
            "deficit": deficit,
            # Sugerencia de compra optimizada.
            "compra_sugerida": compra_sugerida,
            # Nivel de fiabilidad de la predicción de IA (0.0 a 1.0).
            "confianza_ia": pred["confianza"],
            # Etiqueta cualitativa de la confianza (ej. Alta, Media, Baja).
            "etiqueta_confianza": pred["etiqueta"],
            # Indica si el repuesto fue mapeado con datos históricos en el entrenamiento.
            "repuesto_conocido": pred["conocido"],
            # Estado booleano de riesgo de quiebre inmediato.
            "en_quiebre": en_quiebre,
        })

    # Ordena la lista de propuestas colocando primero las de mayor déficit (mayor urgencia logística).
    proposals.sort(key=lambda p: p["deficit"], reverse=True)
    # Recorta la lista de propuestas respetando el límite máximo de resultados establecido.
    proposals = proposals[:limite]

    # Prepara un resumen general consolidado con indicadores claves.
    resumen = {
        # Cantidad total de sugerencias propuestas.
        "total_propuestas": len(proposals),
        # Conteo de ítems que están actualmente en peligro de quiebre de stock.
        "en_quiebre": sum(1 for p in proposals if p["en_quiebre"]),
        # Suma total de unidades físicas de repuestos sugeridas para compra.
        "unidades_a_comprar": round(sum(p["compra_sugerida"] for p in proposals), 2),
        # Mes del pronóstico.
        "mes": mes,
        # Año del pronóstico.
        "anio": anio,
    }
    # Retorna el consolidado del resumen y el listado de propuestas.
    return {"resumen": resumen, "propuestas": proposals}


# Define la función asíncrona encargada de guardar y persistir la orden de compra en la base de datos de Supabase.
async def persist_purchase_order(
    # Recibe el cliente inyectado de Supabase.
    supabase: Client,
    # Lista de ítems con sus respectivas cantidades recomendadas.
    items: List[Dict[str, Any]],
    # Nota u observación descriptiva para la transacción.
    observacion: Optional[str],
) -> Dict[str, Any]:
    # Si la lista de ítems a comprar está vacía.
    if not items:
        # Lanza un error HTTP 400 indicando petición incorrecta.
        raise HTTPException(status_code=400, detail="No hay ítems para generar la orden de compra.")

    # Genera un código correlativo único para la Orden de Compra incluyendo prefijo IA, fecha actual y un hash único corto.
    n_oc = f"OC-IA-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    # Asigna una observación por defecto en caso de que no se haya provisto una personalizada.
    obs = observacion or "Orden de Compra generada automáticamente por el motor de IA (XGBoost demand-forecast)."

    # Inicializa una lista para construir los registros a insertar en base de datos.
    rows = []
    # Itera sobre cada ítem recibido en la petición de persistencia.
    for it in items:
        # Extrae la cantidad a comprar de las claves posibles de la estructura.
        cantidad = float(it.get("compra_sugerida") or it.get("cantidad_compra") or 0)
        # Si la cantidad de compra no es mayor a 0, la ignora para no registrar ítems vacíos.
        if cantidad <= 0:
            # Salta la iteración.
            continue
        # Agrega el registro formateado con las columnas de la tabla 'orden_compra_detalle' en Supabase.
        rows.append({
            # Número identificador de la Orden de Compra común para agrupar los detalles.
            "n_oc": n_oc,
            # ID o código del repuesto.
            "repuesto_id": it["codigo_repuesto"],
            # Cantidad física a adquirir.
            "cantidad_compra": cantidad,
            # Observación general.
            "observacion": obs,
            # Origen predictivo para marcar la trazabilidad logística en la BD.
            "tipo_requerimiento_compra": "IA_PREDICTIVO",
        })

    # Si tras filtrar cantidades positivas no queda ningún registro para insertar.
    if not rows:
        # Lanza un error HTTP 400 indicando que no hay cantidades válidas de compra.
        raise HTTPException(status_code=400, detail="Ningún ítem tiene cantidad de compra válida (> 0).")

    # Intenta insertar los registros construidos en la tabla 'orden_compra_detalle'.
    try:
        # Realiza el insert de todas las filas en bloque (bulk insert) en Supabase.
        resp = supabase.table("orden_compra_detalle").insert(rows).execute()
    # Si ocurre algún error en la inserción (violación de claves foráneas, tipos erróneos, desconexión).
    except Exception as e:
        # Lanza una excepción HTTP 500 Interna del Servidor.
        raise HTTPException(
            # Código de error HTTP 500.
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            # Detalle con el mensaje del error.
            detail=f"Error al persistir la orden de compra: {e}",
        )

    # Retorna un diccionario con información descriptiva de la OC creada de forma exitosa.
    return {
        # Número identificador de la OC creada.
        "n_oc": n_oc,
        # Cantidad de repuestos individuales incluidos en la OC.
        "items_insertados": len(rows),
        # Filas resultantes guardadas e insertadas en base de datos.
        "detalle": resp.data,
        # Mensaje informativo de éxito.
        "mensaje": f"Orden de Compra {n_oc} generada con {len(rows)} ítems (origen: IA).",
    }

