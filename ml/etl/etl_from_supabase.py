# Importa el módulo 'os' de la librería estándar para interactuar con las variables de entorno del sistema operativo.
import os
# Importa el módulo 'logging' para registrar mensajes informativos, advertencias y errores en consola.
import logging
# Importa la clase 'Path' de la librería 'pathlib' para manejar rutas de directorios de manera multiplataforma.
from pathlib import Path

# Importa 'pandas' para manipulación y estructuración de datos tubulares en DataFrames.
import pandas as pd
# Importa 'load_dotenv' para leer y cargar variables del archivo local '.env' al entorno de ejecución de Python.
from dotenv import load_dotenv
# Importa la función 'create_client' y el tipo 'Client' de la librería de Supabase.
from supabase import create_client, Client

# Configura los niveles y formatos del sistema de logging.
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
# Inicializa el logger con el nombre del módulo actual.
log = logging.getLogger(__name__)

# Define la ruta absoluta al directorio raíz del módulo de Machine Learning (subiendo 2 niveles desde este archivo).
ROOT = Path(__file__).parent.parent
# Define el directorio destino para los datos procesados y limpios.
CLEAN_DIR = ROOT / "data" / "clean"
# Define la ruta del archivo CSV final resultante que usará el modelo para entrenar.
OUTPUT_CSV = CLEAN_DIR / "demanda_mensual.csv"
# Define la ruta del archivo de respaldo con los datos combinados en bruto (sin agregación).
RAW_CSV = ROOT / "data" / "raw" / "demanda_raw.csv"


# Función encargada de cargar el archivo .env e inicializar el cliente de Supabase con privilegios.
def get_supabase_client() -> Client:
    # Carga las variables de entorno desde el archivo .env ubicado en el directorio raíz.
    load_dotenv(ROOT / ".env")
    # Obtiene la URL del proyecto.
    url = os.environ.get("SUPABASE_URL")
    # Obtiene la clave secreta de administración (service_role) que bypasea las políticas RLS.
    key = os.environ.get("SUPABASE_SERVICE_KEY")
    # Si alguna de las credenciales no está configurada.
    if not url or not key:
        # Lanza una excepción indicando que las variables son requeridas.
        raise EnvironmentError("SUPABASE_URL y SUPABASE_SERVICE_KEY son requeridos en .env")
    # Inicializa y retorna el cliente.
    return create_client(url, key)


# Función para descargar lotes de registros (paginación) para tablas que excedan el límite de respuesta de Supabase (1000 filas).
def fetch_all(client: Client, table: str, select: str = "*", page_size: int = 1000) -> list[dict]:
    # Inicializa una lista vacía para almacenar todos los registros descargados.
    records = []
    # Posición inicial de lectura de filas (offset).
    offset = 0
    # Bucle infinito para paginar sobre la tabla.
    while True:
        # Realiza la consulta pidiendo un rango inclusivo desde el offset hasta el tamaño máximo por página.
        resp = client.table(table).select(select).range(offset, offset + page_size - 1).execute()
        # Extrae la lista de diccionarios de la respuesta.
        batch = resp.data
        # Si la respuesta está vacía (no quedan registros por descargar).
        if not batch:
            # Rompe el bucle de paginación.
            break
        # Añade el lote descargado a la lista general de registros.
        records.extend(batch)
        # Registra el progreso de la descarga del módulo en los logs.
        log.info(f"  [{table}] Descargados {len(records)} registros...")
        # Si el lote es menor al límite máximo configurado, significa que se leyeron las últimas filas de la tabla.
        if len(batch) < page_size:
            # Rompe el bucle de paginación.
            break
        # Incrementa el offset para la siguiente iteración.
        offset += page_size
    # Devuelve la lista consolidada de diccionarios.
    return records


# Función encargada de extraer las tablas base desde la base de datos de Supabase.
def extract(client: Client) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Mensaje informativo.
    log.info("Extrayendo orden_trabajo...")
    # Descarga los registros de la tabla orden_trabajo seleccionando las columnas necesarias para el modelo.
    ot_records = fetch_all(
        client, "orden_trabajo",
        select="n_ot,vin,fecha,anio,mes,km,tipo_ot_desc,c_estado"
    )
    # Convierte la lista a un DataFrame de pandas.
    df_ot = pd.DataFrame(ot_records)
    # Muestra el total de filas descargadas en logs.
    log.info(f"  orden_trabajo: {len(df_ot)} filas")

    # Mensaje informativo.
    log.info("Extrayendo ot_repuesto...")
    # Descarga los registros de la tabla ot_repuesto (repuestos asociados a cada OT).
    otr_records = fetch_all(
        client, "ot_repuesto",
        select="n_ot,producto_id,descripcion,cantidad"
    )
    # Convierte la lista a un DataFrame de pandas.
    df_otr = pd.DataFrame(otr_records)
    # Muestra en logs el total de filas.
    log.info(f"  ot_repuesto: {len(df_otr)} filas")

    # Mensaje informativo.
    log.info("Extrayendo repuesto...")
    # Descarga los registros de la tabla maestra repuesto.
    rep_records = fetch_all(
        client, "repuesto",
        select="c_repuesto,descripcion,marca"
    )
    # Convierte la lista a un DataFrame de pandas.
    df_rep = pd.DataFrame(rep_records)
    # Muestra en logs.
    log.info(f"  repuesto: {len(df_rep)} filas")

    # Retorna las tres estructuras de datos extraídas de la base de datos.
    return df_ot, df_otr, df_rep


# Función encargada de limpiar, unir (join) y agrupar los datos para generar el dataset de entrenamiento mensual.
def transform(df_ot: pd.DataFrame, df_otr: pd.DataFrame, df_rep: pd.DataFrame) -> pd.DataFrame:
    # ── 1. Limpieza de claves de unión ──────────────────────────────────────────
    # Asegura que la columna de enlace n_ot sea de tipo texto y no contenga espacios al principio o final.
    df_ot["n_ot"] = df_ot["n_ot"].astype(str).str.strip()
    # Limpia n_ot en la tabla relacionadora.
    df_otr["n_ot"] = df_otr["n_ot"].astype(str).str.strip()
    # Asegura que el código de repuesto (producto_id) sea texto limpio.
    df_otr["producto_id"] = df_otr["producto_id"].astype(str).str.strip()

    # ── 2. Descarte de registros inconsistentes ──────────────────────────────────
    # Almacena la longitud inicial de la tabla para reportar en logs cuántas filas fueron depuradas.
    before = len(df_otr)
    # Filtra y elimina filas donde n_ot sea nulo, esté vacío o corresponda a un "0" de prueba.
    df_otr = df_otr[df_otr["n_ot"].notna() & (df_otr["n_ot"] != "") & (df_otr["n_ot"] != "0")]
    # Filtra y elimina filas donde no se defina el código de producto.
    df_otr = df_otr[df_otr["producto_id"].notna() & (df_otr["producto_id"] != "")]
    # Imprime en logs el total antes y después de la limpieza.
    log.info(f"  Filas válidas en ot_repuesto: {before} → {len(df_otr)}")

    # ── 3. Unión Inner Join: repuestos con sus respectivas OTs ──────────────────
    # Cruza ot_repuesto con orden_trabajo mediante la clave común 'n_ot' de forma estricta (inner).
    df_merged = pd.merge(
        # Especifica las columnas de interés en ot_repuesto.
        df_otr[["n_ot", "producto_id", "descripcion", "cantidad"]],
        # Especifica las columnas de interés en orden_trabajo.
        df_ot[["n_ot", "anio", "mes", "km", "tipo_ot_desc"]],
        # Clave común.
        on="n_ot",
        # Método.
        how="inner"
    )
    # Imprime el tamaño del conjunto resultante del join.
    log.info(f"  Filas después del join OT: {len(df_merged)}")

    # ── 4. Unión Left Join con la maestra de repuestos para obtener la marca ─────
    # Cruza con la tabla 'repuesto' para rescatar la marca oficial de cada SKU.
    df_merged = pd.merge(
        # DataFrame de trabajo.
        df_merged,
        # Selecciona y renombra los campos descriptivos de la maestra para evitar colisiones de nombres.
        df_rep[["c_repuesto", "descripcion", "marca"]].rename(
            columns={"descripcion": "descripcion_repuesto", "marca": "marca_repuesto"}
        ),
        # Clave en la tabla de trabajo.
        left_on="producto_id",
        # Clave en la maestra.
        right_on="c_repuesto",
        # Une con left join para no perder filas en caso de SKUs no catalogados en repuestos.
        how="left"
    )

    # ── 5. Casteo y Coerción de tipos de datos ──────────────────────────────────
    # Convierte la cantidad de repuestos a numérica. Si falla, la convierte a nula y la completa con 0.
    df_merged["cantidad"] = pd.to_numeric(df_merged["cantidad"], errors="coerce").fillna(0)
    # Convierte el kilometraje a numérico, completando nulos con 0.
    df_merged["km"] = pd.to_numeric(df_merged["km"], errors="coerce").fillna(0)
    # Convierte el mes a numérico.
    df_merged["mes"] = pd.to_numeric(df_merged["mes"], errors="coerce")
    # Convierte el año a numérico.
    df_merged["anio"] = pd.to_numeric(df_merged["anio"], errors="coerce")

    # Descarta registros que carezcan de mes o año válidos.
    df_merged = df_merged.dropna(subset=["mes", "anio"])
    # Convierte a enteros las columnas de fecha.
    df_merged["mes"] = df_merged["mes"].astype(int)
    # Convierte a enteros.
    df_merged["anio"] = df_merged["anio"].astype(int)

    # ── 6. Persistencia de datos crudos depurados para auditoría ─────────────────
    # Crea las carpetas del archivo raw si no existen en el disco.
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    # Guarda el DataFrame merged en el CSV de auditoría.
    df_merged.to_csv(RAW_CSV, index=False, encoding="utf-8")
    # Registra en logs.
    log.info(f"  Raw guardado en {RAW_CSV} ({len(df_merged)} filas)")

    # ── 7. Agregación Mensual por SKU (repuesto × mes × año) ─────────────────────
    # Agrupa los movimientos para compactarlos a la escala que el modelo XGBoost predice (demanda agregada mensual).
    agg = df_merged.groupby(["producto_id", "mes", "anio"]).agg(
        # Rescata la primera descripción comercial encontrada en el grupo.
        descripcion_repuesto=("descripcion_repuesto", "first"),
        # Rescata la marca.
        marca_repuesto=("marca_repuesto", "first"),
        # Suma el total de unidades demandadas en el mes (target del modelo).
        cantidad_total=("cantidad", "sum"),
        # Promedia el kilometraje de los vehículos atendidos (variable de contexto del modelo).
        km_promedio=("km", "mean"),
        # Extrae la moda (el valor más repetido) del tipo de orden de trabajo (contexto de falla).
        tipo_ot_desc=("tipo_ot_desc", lambda x: x.mode()[0] if len(x) > 0 else ""),
        # Registra la cantidad total de OTs distintas que solicitaron el SKU en ese mes.
        n_ots=("n_ot", "count"),
    ).reset_index()

    # Imprime estadísticas descriptivas generales sobre el dataset resultante de la agregación.
    log.info(f"  Filas agregadas (repuesto × mes × año): {len(agg)}")
    log.info(f"  Repuestos únicos: {agg['producto_id'].nunique()}")
    log.info(f"  Rango de fechas: {agg['anio'].min()}/{agg['mes'].min()} "
             f"→ {agg['anio'].max()}/{agg['mes'].max()}")
    log.info(f"  Demanda promedio por fila: {agg['cantidad_total'].mean():.2f} "
             f"(max: {agg['cantidad_total'].max():.0f})")

    # Devuelve el dataset limpio y agregando mensualmente.
    return agg


# Función encargada de guardar el archivo resultante.
def save(df: pd.DataFrame) -> None:
    # Crea las carpetas destino si no existen en el disco.
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    # Guarda el dataset limpio en un archivo CSV en formato utf-8.
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    # Registra en logs el éxito del guardado.
    log.info(f"✅ CSV guardado en {OUTPUT_CSV} ({len(df)} filas)")


# Función principal del pipeline ETL.
def main():
    # Mensaje inicial en logs.
    log.info("=== ETL AutoX Insight: Supabase → demanda_mensual.csv ===")
    # 1. Obtiene el cliente autenticado de Supabase.
    client = get_supabase_client()
    # 2. Descarga y extrae las tres tablas base.
    df_ot, df_otr, df_rep = extract(client)
    # 3. Limpia y agrega los datos mensuales.
    df_demanda = transform(df_ot, df_otr, df_rep)
    # 4. Guarda el archivo resultante en disco.
    save(df_demanda)

    # Imprime en la consola un informe visual del dataset generado para validación rápida.
    print("\n=== RESUMEN DEL DATASET ===")
    print(f"   Filas totales (repuesto x mes x anio): {len(df_demanda)}")
    print(f"   Repuestos unicos: {df_demanda['producto_id'].nunique()}")
    print(f"   Tipos de OT unicos: {df_demanda['tipo_ot_desc'].nunique()}")
    print(f"   Cantidad minima: {df_demanda['cantidad_total'].min():.0f}")
    print(f"   Cantidad maxima: {df_demanda['cantidad_total'].max():.0f}")
    print(f"   Cantidad media: {df_demanda['cantidad_total'].mean():.2f}")
    print("\n   Top 5 repuestos mas demandados:")
    # Agrupa por SKU para enlistar los 5 más demandados históricamente.
    top5 = (
        df_demanda.groupby(["producto_id", "descripcion_repuesto"])["cantidad_total"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )
    # Itera sobre el top 5 para imprimir los repuestos y sus unidades totales vendidas.
    for (pid, desc), qty in top5.items():
        print(f"   * {pid} | {desc} -> {qty:.0f} unidades totales")
    print()


# Si el script se ejecuta directamente desde la consola del sistema operativo.
if __name__ == "__main__":
    # Llama a la función principal.
    main()

