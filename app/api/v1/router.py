# Importa la clase APIRouter de fastapi.
# APIRouter permite estructurar y agrupar las rutas (endpoints) en diferentes archivos o módulos lógicos.
from fastapi import APIRouter

# Importa los subenrutadores (endpoints) creados para cada módulo de la aplicación.
# Estos archivos contienen los endpoints que responderán a las diferentes peticiones HTTP.
from app.api.v1.endpoints import (
    # auth: Autenticación, login, logout, registro, recuperación.
    # work_orders: Gestión de órdenes de trabajo mecánicas.
    # ml: Endpoint de predicción de demanda de repuestos (Machine Learning).
    # ml_retrain: Endpoint para reentrenar el modelo con nuevos datos.
    # vehicles: Gestión de vehículos del taller.
    # parts: Gestión de inventario de repuestos.
    # purchase_orders: Creación automática de órdenes de compra usando IA.
    auth, work_orders, ml, ml_retrain, vehicles, parts, purchase_orders,
)

# Instancia el enrutador principal de la API V1.
# A este objeto se le acoplarán todos los subenrutadores correspondientes de cada módulo.
api_router = APIRouter()

# Registra las rutas de Autenticación bajo el prefijo "/auth" y la etiqueta de Swagger "auth".
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
# Registra las rutas de Órdenes de Trabajo bajo el prefijo "/work-orders" y la etiqueta "work-orders".
api_router.include_router(work_orders.router, prefix="/work-orders", tags=["work-orders"])
# Registra las rutas de predicción de Machine Learning bajo el prefijo "/ml" y la etiqueta "prediccion-ml".
api_router.include_router(ml.router, prefix="/ml", tags=["prediccion-ml"])
# Registra las rutas de reentrenamiento de Machine Learning bajo el prefijo "/ml" y la etiqueta "prediccion-ml".
api_router.include_router(ml_retrain.router, prefix="/ml", tags=["prediccion-ml"])
# Registra las rutas de Vehículos bajo el prefijo "/vehicles" y la etiqueta "vehicles".
api_router.include_router(vehicles.router, prefix="/vehicles", tags=["vehicles"])
# Registra las rutas de Repuestos / Partes bajo el prefijo "/parts" y la etiqueta "parts".
api_router.include_router(parts.router, prefix="/parts", tags=["parts"])
# Registra las rutas de Órdenes de Compra bajo el prefijo "/purchase-orders" y la etiqueta "ordenes-compra-ia".
api_router.include_router(purchase_orders.router, prefix="/purchase-orders", tags=["ordenes-compra-ia"])


# Define un endpoint GET para la verificación de salud del sistema ("/health") etiquetado como "health".
@api_router.get("/health", tags=["health"])
# Función que procesa la petición de salud del sistema.
def health_check():
    # Retorna un diccionario con estado 'ok' y un mensaje descriptivo para confirmar el correcto funcionamiento de la API.
    return {"status": "ok", "message": "API V1 is functioning correctly"}

