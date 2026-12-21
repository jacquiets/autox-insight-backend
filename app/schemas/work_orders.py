# Importa el tipo 'date' para manejar fechas de forma estandarizada (año-mes-día).
from datetime import date
# Importa 'List' y 'Optional' desde typing para definir colecciones y campos opcionales respectivamente.
from typing import List, Optional
# Importa BaseModel y ConfigDict desde la biblioteca Pydantic para la estructuración y validación de datos.
from pydantic import BaseModel, ConfigDict


# Esquema que representa el estado en el que se encuentra una orden de trabajo (OT).
class EstadoOT(BaseModel):
    # Código único identificativo del estado (ejemplo: "PEN" para pendiente, "ENT" para entregado).
    c_estado: str
    # Descripción textual legible del estado (ejemplo: "Pendiente de Repuesto", "En Proceso").
    descripcion: Optional[str] = None


# Esquema que recopila los datos técnicos del automóvil asociados a la orden de trabajo.
class AutoInfo(BaseModel):
    # Número de identificación vehicular (VIN), que es el número de chasis único a nivel mundial.
    vin: str
    # Matrícula o placa del vehículo, campo opcional.
    placa: Optional[str] = None
    # Marca o fabricante del automóvil (ejemplo: Toyota, Nissan).
    marca: Optional[str] = None
    # Modelo específico del vehículo (ejemplo: Yaris, Versa).
    modelo: Optional[str] = None
    # Año de fabricación del modelo.
    anio_mod: Optional[int] = None
    # Tipo de transmisión (ejemplo: Automática, Mecánica).
    tipo_transmision: Optional[str] = None
    # Tipo de combustible que utiliza (ejemplo: Gasolina, Diésel, GLP, GNV).
    tipo_combustible: Optional[str] = None


# Esquema principal que representa una orden de trabajo (OT) detallada.
class WorkOrderItem(BaseModel):
    # Número de la orden de trabajo (identificador único correlativo).
    n_ot: str
    # Fecha en la cual se creó la orden de trabajo.
    fecha: Optional[date] = None
    # Kilometraje actual del vehículo al ingresar al taller.
    km: Optional[float] = None
    # Rango de kilometraje (útil para clasificar mantenimientos preventivos).
    rango_km: Optional[str] = None
    # Descripción del tipo de orden de trabajo (ejemplo: Correctivo, Preventivo, Garantía).
    tipo_ot_desc: Optional[str] = None
    # Requerimiento o problema reportado por el cliente.
    requerimiento: Optional[str] = None
    # Cantidad de días que tomó o lleva atender la orden de trabajo.
    dias_atencion: Optional[float] = None
    
    # Subobjeto opcional que contiene la información del estado actual de la OT.
    estado: Optional[EstadoOT] = None
    # Subobjeto opcional con la información detallada del vehículo asociado.
    auto: Optional[AutoInfo] = None

    # Configuración interna para permitir que el modelo lea información directamente de objetos ORM / diccionarios.
    model_config = ConfigDict(from_attributes=True)


# Esquema que almacena los metadatos necesarios para implementar paginación en la lista de órdenes de trabajo.
class WorkOrderMetadata(BaseModel):
    # Cantidad total de órdenes de trabajo encontradas en la base de datos para la consulta dada.
    total_records: int
    # Número de página que se está devolviendo actualmente.
    current_page: int
    # Cantidad máxima de registros incluidos por página.
    page_size: int
    # Cantidad total de páginas calculadas según los registros totales y el tamaño de página.
    total_pages: int


# Esquema de respuesta para las solicitudes que listan órdenes de trabajo con paginación.
class WorkOrderListResponse(BaseModel):
    # Contiene la información de paginación de la consulta.
    metadata: WorkOrderMetadata
    # Lista de órdenes de trabajo detalladas que conforman la página de datos actual.
    data: List[WorkOrderItem]


# Esquema que representa un repuesto o parte asociada a una orden de trabajo específica.
class WorkOrderPart(BaseModel):
    # Identificador único de la línea de repuesto asociada.
    id: int
    # Código identificativo del producto o repuesto (c_repuesto).
    producto_id: Optional[str] = None
    # Nombre o descripción del repuesto.
    descripcion: Optional[str] = None
    # Marca del repuesto asociado.
    marca: Optional[str] = None
    # Cantidad de unidades utilizadas de este repuesto.
    cantidad: Optional[float] = None
    # Precio de venta por unidad de este repuesto.
    precio_unitario: Optional[float] = None
    # Costo total cobrado por este repuesto (cantidad multiplicado por precio unitario).
    total: Optional[float] = None
    # Código de la moneda de la transacción (ejemplo: USD, PEN).
    c_moneda: Optional[str] = None

    # Configuración interna para permitir que el modelo lea información directamente de objetos ORM / diccionarios.
    model_config = ConfigDict(from_attributes=True)

