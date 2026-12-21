# Importa los tipos 'List' y 'Optional' desde la librería estándar 'typing' de Python.
# 'List' se usa para definir colecciones de datos del mismo tipo, y 'Optional' para indicar que un campo puede aceptar valores nulos (None).
from typing import List, Optional
# Importa 'BaseModel' y 'ConfigDict' de la librería de validación Pydantic.
from pydantic import BaseModel, ConfigDict

# Esquema que representa un repuesto o parte individual.
class PartItem(BaseModel):
    # Código único que identifica al repuesto. Es de tipo texto.
    c_repuesto: str
    # Descripción del repuesto, campo opcional que por defecto es nulo (None).
    descripcion: Optional[str] = None
    # Marca del fabricante del repuesto, opcional y nulo por defecto.
    marca: Optional[str] = None

    # Configuración del modelo Pydantic.
    # 'from_attributes=True' permite inicializar este modelo leyendo propiedades directo desde objetos ORM u otros diccionarios complejos.
    model_config = ConfigDict(from_attributes=True)

# Esquema que representa los metadatos de paginación al listar repuestos.
class PartMetadata(BaseModel):
    # Cantidad total de registros de repuestos encontrados en la base de datos.
    total_records: int
    # Número de la página que se está visualizando actualmente.
    current_page: int
    # Cantidad máxima de registros mostrados en una sola página.
    page_size: int
    # Cantidad total de páginas resultantes basadas en el tamaño de la página.
    total_pages: int

# Esquema de respuesta para las peticiones de lista de repuestos paginadas.
class PartListResponse(BaseModel):
    # Bloque de metadatos de paginación (definido por el esquema PartMetadata arriba).
    metadata: PartMetadata
    # Lista de repuestos individuales que corresponden a la página solicitada (del tipo PartItem).
    data: List[PartItem]

