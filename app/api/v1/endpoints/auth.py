# Importa las clases y utilidades de FastAPI para crear rutas, gestionar cookies, dependencias, excepciones HTTP, respuestas y códigos de estado.
from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
# Importa la clase Client de Supabase para poder tipar de manera estática el cliente de base de datos.
from supabase import Client

# Importa el objeto global de variables de entorno/configuraciones.
from app.core.config import settings
# Importa la dependencia para inyectar el cliente estándar de Supabase en los endpoints.
from app.core.supabase import get_supabase
# Importa la función constructora del cliente administrador de Supabase (con bypass de RLS).
from app.core.supabase_admin import get_supabase_admin
# Importa los esquemas de validación de datos necesarios para las peticiones y respuestas de este controlador.
from app.schemas.auth import (
    # Esquema de datos de entrada para Login.
    LoginRequest,
    # Esquema de datos de salida para Login.
    LoginResponse,
    # Esquema de datos de confirmación de cambio de contraseña.
    PasswordResetConfirm,
    # Esquema de datos de solicitud de reenvío de email de recuperación.
    PasswordResetRequest,
    # Esquema con los datos públicos del perfil de usuario.
    UserPublic,
)
# Importa el servicio lógico que maneja la autenticación y lectura del perfil del usuario.
from app.services.auth import login_user

# Instancia el enrutador para agrupar todas las rutas de autenticación.
router = APIRouter()

# Define la constante con el nombre de la cookie de sesión que almacenará el token JWT.
# HttpOnly evita que scripts JavaScript maliciosos accedan al token (prevención contra ataques XSS).
# Secure=True garantiza que solo viaje por HTTPS y samesite="none" permite llamadas cross-site.
AUTH_COOKIE_NAME = "autox_access_token"


# Define un endpoint POST para iniciar sesión, devolviendo la estructura LoginResponse.
@router.post("/login", response_model=LoginResponse, summary="Iniciar sesion")
# Función controladora de la petición de Login.
async def login(
    # Valida el JSON de entrada contra el esquema LoginRequest.
    credentials: LoginRequest,
    # Recibe la respuesta HTTP para poder inyectarle la cookie de autenticación.
    response: Response,
    # Inyecta el cliente estándar de Supabase.
    supabase: Client = Depends(get_supabase),
) -> LoginResponse:
    # Llama al servicio login_user que verifica las credenciales y trae el perfil de usuario de la base de datos.
    access_token, user_public = await login_user(credentials, supabase)

    # Añade el token JWT en las cookies de la respuesta del navegador.
    response.set_cookie(
        # Nombre de la cookie establecida.
        key=AUTH_COOKIE_NAME,
        # Token de acceso JWT encriptado.
        value=access_token,
        # Activa la protección HttpOnly para bloquear el acceso de JavaScript.
        httponly=True,
        # Requiere canal SSL/HTTPS para transmitirse en el navegador.
        secure=True,
        # Permite transferir la cookie entre dominios cruzados (útil al separar frontend de backend).
        samesite="none",
        # Expira en 8 horas (tiempo en segundos: 60 seg * 60 min * 8).
        max_age=60 * 60 * 8,
        # Disponible para todo el árbol de directorios de la API.
        path="/",
    )

    # Retorna el esquema de respuesta LoginResponse serializando los datos y notificando el éxito del inicio de sesión.
    return LoginResponse(
        # Mensaje de éxito del proceso.
        message="Sesion iniciada correctamente.",
        # Token JWT de acceso (se devuelve de respaldo, aunque la sesión persiste vía cookies).
        access_token=access_token,
        # Datos del perfil público del usuario autenticado.
        user=user_public,
    )


# Define un endpoint POST para cerrar sesión.
@router.post("/logout", summary="Cerrar sesion")
# Función controladora del cierre de sesión.
async def logout(
    # Recibe la respuesta HTTP para eliminar las cookies del cliente.
    response: Response,
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
):
    # Llama al método sign_out de Supabase Auth para invalidar la sesión del usuario a nivel servidor.
    supabase.auth.sign_out()
    # Ordena al navegador eliminar la cookie de sesión expirándola inmediatamente (path="/" es mandatorio).
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    # Retorna un diccionario con el mensaje confirmando la desconexión.
    return {"message": "Sesion cerrada correctamente."}


# Define un endpoint GET para obtener la información del perfil del usuario actual autenticado.
@router.get("/me", response_model=UserPublic, summary="Perfil del usuario autenticado")
# Función controladora de la lectura del perfil.
async def get_me(
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
    # Lee y busca de forma automática el token en las cookies de la solicitud HTTP. Por defecto es opcional.
    autox_access_token: str | None = Cookie(default=None),
) -> UserPublic:
    # Si la cookie con el token de acceso no está presente en la solicitud HTTP.
    if not autox_access_token:
        # Lanza una excepción 401 que indica que el usuario no tiene una sesión activa.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="No autenticado.",
        )

    # Intenta validar y verificar la vigencia del token contra los servidores de Supabase Auth.
    try:
        # Llama a Supabase Auth para extraer la información asociada al token.
        user_response = supabase.auth.get_user(autox_access_token)
    # Si el token es inválido, manipulado, mal formateado o ha expirado.
    except Exception:
        # Lanza un error HTTP 401 indicando sesión inválida.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="Sesion invalida o expirada.",
        )

    # Comprueba si la respuesta del servidor es inválida o no contiene un usuario cargado.
    if not user_response or not user_response.user:
        # Lanza un error HTTP 401 de sesión expirada.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="Sesion invalida o expirada.",
        )

    # Obtiene el UUID del usuario del token verificado.
    user_id = user_response.user.id

    # Consulta a la base de datos la fila del usuario en nuestra tabla de negocio 'usuario'.
    profile_response = (
        # Selecciona la tabla 'usuario'.
        supabase.table("usuario")
        # Define los campos del perfil.
        .select("correo_corporativo, nombre_completo, cargo")
        # Filtra por el id correspondiente.
        .eq("id", user_id)
        # Trae una sola fila.
        .single()
        # Ejecuta la consulta.
        .execute()
    )

    # Si no existe un registro del perfil de usuario en la tabla interna.
    if not profile_response.data:
        # Lanza un error HTTP 404 de recurso no encontrado.
        raise HTTPException(
            # Código de estado HTTP 404.
            status_code=status.HTTP_404_NOT_FOUND,
            # Detalle del error.
            detail="Perfil de usuario no encontrado.",
        )

    # Asigna la información a la variable data.
    data = profile_response.data
    # Retorna la información instanciando el esquema UserPublic con los datos obtenidos.
    return UserPublic(
        # Correo.
        correo_corporativo=data["correo_corporativo"],
        # Nombre.
        nombre_completo=data["nombre_completo"],
        # Cargo.
        cargo=data["cargo"],
    )


# Define un endpoint POST para solicitar el envío del correo de recuperación de contraseña.
@router.post(
    # Ruta del endpoint.
    "/request-reset",
    # Resumen en Swagger.
    summary="Solicitar email de recuperacion de contrasena",
    # Código HTTP exitoso 200.
    status_code=status.HTTP_200_OK,
)
# Función controladora del envío de correo.
async def request_password_reset(
    # Valida el JSON de entrada con el esquema PasswordResetRequest.
    body: PasswordResetRequest,
    # Inyecta el cliente de Supabase.
    supabase: Client = Depends(get_supabase),
):
    # Genera la URL a la que se redirigirá al usuario tras hacer clic en el enlace de su correo.
    redirect_url = f"{settings.FRONTEND_URL}/reset-password"

    # Intenta enviar el email de restablecimiento mediante la API de Supabase Auth.
    try:
        # Ejecuta la solicitud de reenvío de contraseña.
        supabase.auth.reset_password_for_email(
            # Correo electrónico de destino.
            body.email,
            # Configura la opción de redirección al frontend tras completar el clic.
            options={"redirect_to": redirect_url},
        )
    # Captura cualquier excepción técnica ocurrida durante el envío.
    except Exception:
        # Hace un pass silencioso para evitar dar pistas a posibles atacantes sobre si el email existe o no en el sistema.
        pass

    # Retorna un diccionario con un mensaje general unificado para proteger contra ataques de enumeración de usuarios.
    return {
        "message": "Si el correo esta registrado, recibiras un enlace para restablecer tu contrasena."
    }


# Define un endpoint POST para confirmar el cambio de contraseña usando el token OTP temporal.
@router.post(
    # Ruta del endpoint.
    "/confirm-reset",
    # Resumen de Swagger.
    summary="Confirmar el nuevo password usando el token del email",
    # Código HTTP de éxito 200.
    status_code=status.HTTP_200_OK,
)
# Función controladora del restablecimiento final.
async def confirm_password_reset(
    # Valida el JSON de entrada con el esquema PasswordResetConfirm (token de acceso + nueva contraseña).
    body: PasswordResetConfirm,
):
    # Instancia el cliente administrador de Supabase que permite saltarse políticas RLS y actualizar contraseñas.
    supabase_admin = get_supabase_admin()

    # Intenta validar la vigencia del token de acceso enviado por el frontend.
    try:
        # Llama a get_user usando el cliente admin con el token que el frontend obtuvo al validar el OTP.
        user_response = supabase_admin.auth.get_user(body.access_token)
    # Si el token es inválido o ha expirado.
    except Exception:
        # Lanza un error HTTP 401 indicando enlace corrupto o expirado.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="El enlace de recuperacion es invalido o ha expirado.",
        )

    # Comprueba si la respuesta es inválida o no contiene un usuario cargado.
    if not user_response or not user_response.user:
        # Lanza un error HTTP 401.
        raise HTTPException(
            # Código de estado HTTP 401.
            status_code=status.HTTP_401_UNAUTHORIZED,
            # Detalle del error.
            detail="El enlace de recuperacion es invalido o ha expirado.",
        )

    # Extrae el UUID del usuario del token verificado.
    user_id = user_response.user.id

    # Intenta actualizar la contraseña del usuario utilizando el ID obtenido y los privilegios de administrador.
    try:
        # Llama al módulo admin de Supabase Auth para actualizar la contraseña del usuario por su ID de forma directa.
        supabase_admin.auth.admin.update_user_by_id(
            # UUID del usuario.
            user_id,
            # Nueva contraseña a establecer.
            {"password": body.new_password},
        )
    # Si la contraseña no es lo suficientemente fuerte o si el servicio de administración falla.
    except Exception as exc:
        # Lanza un error HTTP 400 Bad Request detallando la causa.
        raise HTTPException(
            # Código de error HTTP 400.
            status_code=status.HTTP_400_BAD_REQUEST,
            # Detalle descriptivo de la falla.
            detail=f"No se pudo actualizar la contrasena: {exc}",
        )

    # Retorna un diccionario con el mensaje confirmando la actualización exitosa.
    return {"message": "Contrasena actualizada correctamente. Ya puedes iniciar sesion."}

