# Importa BaseModel y ConfigDict desde la librería de validación Pydantic para estructurar los datos de salida.
from pydantic import BaseModel, ConfigDict


# Esquema que resume la cantidad de vehículos agrupados por marca y modelo.
class VehicleBrandSummary(BaseModel):
    # Nombre del fabricante del vehículo (ejemplo: Toyota, Nissan).
    marca: str
    # Nombre del modelo comercial del vehículo (ejemplo: Corolla, Sentra).
    modelo: str
    # Cantidad total de vehículos que coinciden con esta marca y modelo en la base de datos.
    cantidad_vehiculos: int

    # Configuración interna del modelo para permitir que Pydantic lea los atributos directamente desde objetos complejos/ORM.
    model_config = ConfigDict(from_attributes=True)

