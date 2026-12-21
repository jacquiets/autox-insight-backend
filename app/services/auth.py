# Importa HTTPException y status desde FastAPI para lanzar errores HTTP controlados (como 401 no autorizado o 404 no encontrado).
from fastapi import HTTPException, status
# Importa la clase Client desde supabase para tipar el cliente que usaremos para comunicarnos con Supabase.
from supabase import Client

# Importa los esquemas LoginRequest y UserPublic para la validación de entrada de credenciales y la estructura de salida.
from app.schemas.auth import LoginRequest, UserPublic


# Define la función asíncrona 'login_user' que se encarga de la lógica de autenticación de un usuario.
# Recibe las credenciales (LoginRequest) y el cliente de Supabase. Retorna una tupla con el token de acceso (str) y los datos públicos del usuario.
async def login_user(credentials: LoginRequest, supabase: Client) -> tuple[str, UserPublic]:
    # Intenta realizar la autenticación del usuario mediante correo y contraseña.
    try:
        # Llama a la API de Supabase Auth para iniciar sesión con contraseña, pasando un diccionario con los datos.
        auth_response = supabase.auth.sign_in_with_password(
            # Diccionario con el correo electrónico y la contraseña enviados por el cliente.
            {"email": credentials.email, "password": credentials.password}
        )
    # Si ocurre algún error en el proceso (ejemplo: credenciales inválidas o error de red).
    except Exception:
        # Lanza una excepción HTTP con estado 401 No Autorizado y un mensaje genérico por seguridad.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="Credenciales incorrectas.",
        )

    # Si la respuesta de autenticación no contiene una sesión válida o un objeto usuario.
    if not auth_response.session or not auth_response.user:
        # Lanza un error HTTP 401 No Autorizado por credenciales incorrectas.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="Credenciales incorrectas.",
        )

    # Extrae el token de acceso (JWT) generado por Supabase para la sesión actual del usuario.
    access_token = auth_response.session.access_token

    # Obtiene el UUID único que Supabase Auth le asignó al usuario recién autenticado.
    user_id = auth_response.user.id

    # Busca los datos del perfil de usuario en nuestra tabla interna de negocio 'usuario'.
    profile_response = (
        # Selecciona la tabla de base de datos llamada 'usuario'.
        supabase.table("usuario")
        # Especifica los campos que queremos traer para evitar traer datos innecesarios.
        .select("correo_corporativo, nombre_completo, cargo")
        # Filtra la fila donde la columna 'id' (UUID de base de datos) coincida con el UUID de autenticación.
        .eq("id", user_id)
        # Indica que esperamos un único registro (o ninguno).
        .single()
        # Ejecuta la consulta de manera síncrona/asíncrona contra Supabase.
        .execute()
    )

    # Comprueba si no se encontraron datos de perfil asociados a ese UUID.
    if not profile_response.data:
        # Lanza un error HTTP 404 indicando que el perfil del usuario no existe.
        raise HTTPException(
            # Código de estado HTTP 404.
            status_code=status.HTTP_404_NOT_FOUND,
            # Detalle del error.
            detail="Perfil de usuario no encontrado.",
        )

    # Asigna la información obtenida a la variable 'user_data'.
    user_data = profile_response.data
    # Instancia el esquema de datos público 'UserPublic' mapeando las propiedades obtenidas del perfil en la BD.
    user_public = UserPublic(
        # Asigna el correo corporativo del perfil de la BD.
        correo_corporativo=user_data["correo_corporativo"],
        # Asigna el nombre completo del perfil de la BD.
        nombre_completo=user_data["nombre_completo"],
        # Asigna el cargo/puesto de trabajo del perfil de la BD.
        cargo=user_data["cargo"],
    )

    # Retorna la tupla con el token de acceso y la información estructurada del usuario.
    return access_token, user_public

