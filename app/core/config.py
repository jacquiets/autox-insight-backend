# Importa la clase field_validator desde la librería pydantic.
# Esta librería (Pydantic) se utiliza para validar y estructurar datos en Python mediante tipos de datos.
# El validador de campos (field_validator) nos permite aplicar reglas de validación personalizadas a campos específicos.
from pydantic import field_validator
# Importa BaseSettings y SettingsConfigDict desde pydantic_settings.
# Esta librería es una extensión de Pydantic que ayuda a manejar la configuración de la aplicación
# cargando variables desde archivos de entorno (.env) y validándolas automáticamente.
from pydantic_settings import BaseSettings, SettingsConfigDict


# Definición de la clase Settings que hereda de BaseSettings.
# Esta clase representa la estructura de toda la configuración y variables de entorno del sistema backend.
class Settings(BaseSettings):
    # Nombre del proyecto que se utilizará en la documentación de la API y metadatos.
    # Por defecto tiene el valor "FastAPI Supabase Backend" si no se redefine en el archivo .env.
    PROJECT_NAME: str = "FastAPI Supabase Backend"
    
    # Booleano que define si la aplicación corre en modo depuración (DEBUG).
    # Si es True, mostrará errores detallados y la documentación interactiva de la API estará disponible.
    DEBUG: bool = True
    
    # Prefijo que tendrán todas las rutas (endpoints) de la versión 1 de nuestra API.
    # Por defecto se establece como "/api/v1".
    API_V1_STR: str = "/api/v1"

    # URL del proyecto de Supabase (el backend/base de datos serverless).
    # Este valor se obtiene del panel de Supabase y es requerido para la conexión básica.
    SUPABASE_URL: str = "https://your-project-id.supabase.co"
    
    # Llave anónima pública de Supabase (anon key).
    # Se usa para interactuar con la base de datos respetando las políticas de seguridad a nivel de fila (RLS).
    SUPABASE_KEY: str = "your-supabase-anon-key"

    # Clave de servicio de Supabase (service_role key).
    # Se usa únicamente en el lado del servidor para tareas administrativas de bypass, como forzar reseteo de contraseñas.
    # IMPORTANTE: Nunca se debe exponer al frontend por motivos de seguridad extrema.
    SUPABASE_SERVICE_KEY: str = ""

    # URL pública del frontend (para construir el redirect del email de reseteo de contraseña u otras redirecciones).
    # Ejemplo: https://autox-insight-x.vercel.app
    FRONTEND_URL: str = "http://localhost:8080"

    # Lista o cadena de orígenes permitidos en la configuración de CORS.
    # Define qué dominios (frontends) tienen permiso para hacer peticiones HTTP a este backend.
    ALLOWED_ORIGINS: list[str] | str = [
        "http://localhost:5173",  # Dirección típica de desarrollo en Vite (React/Vue)
        "http://localhost:3000",  # Dirección típica de desarrollo en Next.js / React tradicional
        "http://localhost:8080",  # Otra dirección alternativa de puerto de desarrollo local
    ]

    # Decorador que indica que este método validará y preprocesará el campo "ALLOWED_ORIGINS".
    # El modo "before" significa que el método se ejecuta antes de que Pydantic intente convertir el tipo de dato.
    @field_validator("ALLOWED_ORIGINS", mode="before")
    # Define que este es un método de clase, por lo que recibe la clase (cls) como primer parámetro en lugar del objeto (self).
    @classmethod
    # Función que procesa los orígenes CORS si vienen en formato string separado por comas en lugar de una lista.
    def assemble_cors_origins(cls, v: str | list[str]) -> list[str] | str:
        # Verifica si el valor de entrada es un string y no empieza con corchete "[" (lo que indicaría un JSON/lista directa).
        if isinstance(v, str) and not v.startswith("["):
            # Separa el string por comas, quita los espacios extras alrededor de cada dominio y filtra elementos vacíos.
            return [i.strip() for i in v.split(",") if i.strip()]
        # Si ya es una lista o tiene formato JSON/lista, lo retorna tal cual.
        return v

    # Configuración interna del modelo de configuraciones usando SettingsConfigDict de Pydantic.
    model_config = SettingsConfigDict(
        # Especifica el nombre del archivo del cual cargar las variables de entorno de forma local.
        env_file=".env",
        # Define la codificación del archivo de variables de entorno, que por defecto es utf-8.
        env_file_encoding="utf-8",
        # Indica si se debe distinguir entre mayúsculas y minúsculas al mapear variables de entorno a atributos del modelo.
        case_sensitive=True,
        # Define qué hacer si se pasan variables adicionales no definidas en el modelo. "ignore" las descarta silenciosamente.
        extra="ignore",
    )


# Instancia única y global del objeto Settings.
# Esta variable 'settings' será la que importemos en todo el proyecto para leer las variables de configuración.
settings = Settings()

