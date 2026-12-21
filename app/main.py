# Importa el decorador 'asynccontextmanager' desde la biblioteca estándar de Python 'contextlib'.
# Permite definir administradores de contexto asíncronos para gestionar recursos al iniciar/apagar el servidor.
from contextlib import asynccontextmanager

# Importa la clase principal 'FastAPI' para poder instanciar y configurar nuestra aplicación web.
from fastapi import FastAPI
# Importa el middleware 'CORSMiddleware' de FastAPI para manejar el Intercambio de Recursos de Origen Cruzado (CORS).
from fastapi.middleware.cors import CORSMiddleware

# Importa las configuraciones del proyecto (variables de entorno cargadas del archivo .env).
from app.core.config import settings
# Importa el enrutador general 'api_router' que unifica todos los endpoints de la API versión 1.
from app.api.v1.router import api_router
# Importa la función 'load_model' del endpoint/controlador de ML para precargar el modelo XGBoost en memoria RAM.
from app.api.v1.endpoints.ml import load_model


# Define un administrador de contexto asíncrono para gestionar el ciclo de vida (lifespan) de la aplicación.
@asynccontextmanager
# Esta función se ejecuta una vez al arrancar la aplicación (antes de recibir peticiones) y una vez al cerrarse.
async def lifespan(app: FastAPI):
    # Bloque de inicio (Startup): Se ejecuta inmediatamente al levantar el servidor.
    # Carga el archivo ml/model.pkl desde el disco a la memoria RAM para que las predicciones sean instantáneas.
    load_model()
    # Cede el control a la aplicación de FastAPI para que comience a escuchar y procesar solicitudes HTTP.
    yield
    # Bloque de finalización (Shutdown): Aquí se podría liberar memoria o cerrar conexiones de bases de datos si fuera necesario.


# Instancia el objeto principal de la aplicación FastAPI.
app = FastAPI(
    # Asigna el título del proyecto extraído de las configuraciones globales.
    title=settings.PROJECT_NAME,
    # Pasa el gestor del ciclo de vida que acabamos de definir arriba.
    lifespan=lifespan,
    # Define la ruta de especificación OpenAPI en JSON solo si el modo DEBUG está activado (evita exponer info sensible en prod).
    openapi_url=f"{settings.API_V1_STR}/openapi.json" if settings.DEBUG else None,
    # Define la ruta para la interfaz interactiva Swagger UI de la documentación, solo en modo DEBUG.
    docs_url=f"{settings.API_V1_STR}/docs" if settings.DEBUG else None,
    # Define la ruta para la interfaz interactiva alternativa ReDoc de la documentación, solo en modo DEBUG.
    redoc_url=f"{settings.API_V1_STR}/redoc" if settings.DEBUG else None,
)

# Añade el middleware para la gestión de CORS (Intercambio de Recursos de Origen Cruzado).
app.add_middleware(
    # Registra la clase CORSMiddleware en la cadena de middleware de FastAPI.
    CORSMiddleware,
    # Especifica cuáles dominios externos tienen permitido hacer peticiones HTTP al backend (definido en config.py).
    allow_origins=settings.ALLOWED_ORIGINS,
    # Permite el envío de cookies y credenciales de autenticación en las solicitudes de origen cruzado.
    allow_credentials=True,
    # Permite cualquier método HTTP (GET, POST, PUT, DELETE, OPTIONS, etc.) desde los orígenes admitidos.
    allow_methods=["*"],
    # Permite cualquier encabezado HTTP (headers) personalizado enviado por el frontend.
    allow_headers=["*"],
)

# Registra e integra el enrutador principal del API versión 1 en la aplicación, agregando el prefijo configurado (/api/v1).
app.include_router(api_router, prefix=settings.API_V1_STR)

# Define una ruta GET básica en la raíz de la API ("/") con fines de prueba rápida y monitoreo de estado.
@app.get("/", tags=["root"])
# Función controladora del endpoint raíz.
def root_route():
    # Retorna un diccionario con un mensaje de bienvenida y estado, que FastAPI serializará automáticamente a formato JSON.
    return {
        # Mensaje dinámico usando el nombre del proyecto configurado.
        "message": f"Welcome to {settings.PROJECT_NAME}",
        # Enlace a la documentación interactiva Swagger si el debug está activo, facilitando el acceso rápido en desarrollo.
        "docs_url": f"{settings.API_V1_STR}/docs" if settings.DEBUG else None,
        # Estado activo de la aplicación.
        "status": "active"
    }

