# Importa la función 'create_client' y el tipo 'Client' desde la librería oficial de Supabase.
# Esta librería nos permite conectarnos e interactuar con la base de datos de Supabase.
from supabase import create_client, Client
# Importa el objeto global de configuraciones 'settings' para leer las credenciales de conexión.
from app.core.config import settings

# Crea y expone una única instancia del cliente de Supabase de manera global.
# Se le pasan como parámetros la URL del proyecto y la clave pública (anon key) configuradas en las variables de entorno.
supabase: Client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)

# Define una función helper que sirve para inyectar la dependencia de Supabase en FastAPI.
# Retorna la instancia global del cliente para que los endpoints puedan hacer consultas a la base de datos.
def get_supabase() -> Client:
    # Devuelve el cliente de Supabase global ya inicializado.
    return supabase

