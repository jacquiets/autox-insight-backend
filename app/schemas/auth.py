# Importa las clases base de validación: BaseModel (modelo base), EmailStr (validador de correos) y field_validator (validador de campo personalizado).
# Pydantic nos asegura que cualquier dato que llegue a nuestra API cumpla con los tipos especificados.
from pydantic import BaseModel, EmailStr, field_validator


# Define el esquema de datos esperado cuando un usuario intenta iniciar sesión (Login).
class LoginRequest(BaseModel):
    # Campo email que debe ser una dirección de correo válida estructurada (ejemplo@dominio.com).
    email: EmailStr
    # Campo password que representa la contraseña ingresada por el usuario en texto plano.
    password: str


# Define el esquema de datos esperado cuando se solicita enviar un email de recuperación de contraseña.
class PasswordResetRequest(BaseModel):
    # Campo email que debe ser una dirección de correo válida para buscar al usuario.
    email: EmailStr


# Define el esquema de datos esperado al confirmar el cambio de contraseña utilizando el token enviado.
class PasswordResetConfirm(BaseModel):
    # El token de acceso temporal enviado por Supabase en el enlace de recuperación.
    access_token: str
    # La nueva contraseña seleccionada por el usuario.
    new_password: str

    # Decorador que le dice a Pydantic que ejecute esta validación específica sobre el campo 'new_password'.
    @field_validator("new_password")
    # Define el validador como un método de clase para no requerir instanciación previa.
    @classmethod
    # Función que verifica si la nueva contraseña cumple con los requisitos mínimos de seguridad.
    def validate_password_strength(cls, v: str) -> str:
        # Comprueba si la contraseña es menor de 8 caracteres de longitud.
        if len(v) < 8:
            # Lanza un error de valor si es demasiado corta.
            raise ValueError("La contraseña debe tener al menos 8 caracteres.")
        # Comprueba si la contraseña carece de números.
        if not any(c.isdigit() for c in v):
            # Lanza un error si no contiene ningún dígito.
            raise ValueError("La contraseña debe contener al menos un número.")
        # Comprueba si contiene caracteres especiales peligrosos propensos a inyección SQL o scripts (; < > " ').
        if any(c in ";<>\"'" for c in v):
            # Lanza un error de valor si se detectan estos caracteres prohibidos.
            raise ValueError("La contraseña contiene caracteres no permitidos.")
        # Si la contraseña supera todas las reglas, se retorna el valor limpio y validado.
        return v


# Define el esquema de datos público de un usuario que puede enviarse de forma segura al frontend.
class UserPublic(BaseModel):
    # Correo corporativo del empleado.
    correo_corporativo: str
    # Nombre y apellido completo del empleado.
    nombre_completo: str
    # Puesto o cargo laboral que ocupa en la organización.
    cargo: str


# Define el esquema de respuesta que la API enviará tras un inicio de sesión exitoso.
class LoginResponse(BaseModel):
    # Un mensaje informativo (ej. "Inicio de sesión exitoso").
    message: str
    # El token JWT generado para que el cliente lo incluya en cabeceras o cookies en futuras peticiones.
    access_token: str
    # Objeto con los datos públicos del usuario que acaba de iniciar sesión.
    user: UserPublic

