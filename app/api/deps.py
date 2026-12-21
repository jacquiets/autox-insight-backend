# Importa las utilidades de FastAPI necesarias para manejar dependencias, errores HTTP, peticiones generales y códigos de estado.
from fastapi import Depends, HTTPException, Request, status
# Importa las clases de seguridad HTTPBearer y HTTPAuthorizationCredentials para el manejo de autenticación por Token.
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
# Importa la clase Client de Supabase para poder tipar correctamente el cliente inyectado.
from supabase import Client

# Importa el ayudante de inyección de dependencia que obtiene la instancia activa del cliente Supabase.
from app.core.supabase import get_supabase

# Instancia el esquema HTTPBearer. Extraerá automáticamente el token del encabezado 'Authorization: Bearer <token>'.
# Se usa 'auto_error=False' para que no arroje error si no está presente en la cabecera, permitiendo buscar el token en cookies.
bearer_scheme = HTTPBearer(auto_error=False)

# Define la función que sirve de dependencia para extraer el token JWT del usuario actual de la petición HTTP.
def get_current_user_token(
    # Recibe la petición HTTP cruda del cliente para poder leer las cookies.
    request: Request,
    # Inyecta el token Bearer extraído de la cabecera usando 'bearer_scheme'. Por defecto es opcional.
    auth: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    # Inyecta el cliente de Supabase usando el helper 'get_supabase'.
    supabase: Client = Depends(get_supabase),
) -> str:
    # Inicializa la variable token como nula (None) por defecto.
    token = None

    # Intenta obtener el token del encabezado Authorization Bearer (útil para Swagger, Apps Móviles, Postman).
    if auth and auth.credentials:
        # Si existe el encabezado y tiene credenciales, asigna ese token a la variable.
        token = auth.credentials
    # Si no se encuentra en el encabezado, busca en la cookie HttpOnly con nombre 'autox_access_token' (útil para Frontend Web).
    elif "autox_access_token" in request.cookies:
        # Obtiene el valor del token guardado bajo la cookie de acceso de la petición.
        token = request.cookies.get("autox_access_token")

    # Si no se encontró ningún token en ninguna de las dos ubicaciones (cabeceras o cookies).
    if not token:
        # Lanza una excepción HTTP 401 que indica falta de autenticación.
        raise HTTPException(
            # Define el código de estado 401 No Autorizado.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Mensaje claro para el cliente/frontend indicando que falta autenticarse.
            detail="No estás autenticado. Provee un token válido.",
            # Indica en el encabezado de respuesta el método de autenticación requerido.
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Intenta validar la autenticidad y vigencia del token contra los servidores de Supabase Auth.
    try:
        # Llama al método 'get_user' del servicio Auth de Supabase pasándole el token JWT recibido.
        user_response = supabase.auth.get_user(token)
        # Comprueba si no se obtuvo una respuesta válida o si no contiene la información del usuario correspondiente.
        if not user_response or not user_response.user:
            # Lanza un error genérico de valor si no es válido, el cual será capturado por el bloque 'except'.
            raise ValueError("Token inválido o expirado")
    # Captura cualquier excepción generada durante el proceso de verificación del token.
    except Exception:
        # Lanza una excepción HTTP 401 informando al usuario que su sesión no es válida.
        raise HTTPException(
            # Define el código de estado 401 No Autorizado.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Mensaje claro indicando la razón del fallo del token.
            detail="Token inválido o expirado.",
            # Especifica el encabezado estándar para informar que se requiere Bearer authentication.
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Si el token es completamente válido y activo, se retorna para su posterior uso.
    return token

