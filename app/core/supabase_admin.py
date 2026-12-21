# Importa la función 'create_client' y el tipo 'Client' desde la librería de Supabase para instanciar el cliente.
from supabase import create_client, Client
# Importa la configuración global del sistema para leer la URL de Supabase y la clave de servicio (service_role).
from app.core.config import settings


# Define la función para inicializar y obtener el cliente con permisos de administrador.
# Este rol permite realizar operaciones de bypass sobre las políticas de seguridad de Supabase (RLS).
def get_supabase_admin() -> Client:
    # Comprueba si la clave de servicio privilegiada está configurada en las variables de entorno.
    if not settings.SUPABASE_SERVICE_KEY:
        # Si la clave no está configurada, lanza un error de ejecución en tiempo de ejecución (RuntimeError).
        raise RuntimeError(
            # Mensaje descriptivo informando al desarrollador que falta la variable.
            "SUPABASE_SERVICE_KEY no esta configurada. "
            # Sugerencia de dónde debe ser agregada la variable de entorno.
            "Agregala como variable de entorno en Railway."
        )

    # Inicializa y retorna un cliente de Supabase usando la URL del proyecto y la clave de servicio privada.
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)

