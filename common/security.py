"""Utilidades de seguridad compartidas (redacción de secretos)."""

from urllib.parse import urlsplit, urlunsplit


def redact_url(url):
    """Devuelve una URL segura para logs ocultando credenciales embebidas.

    Si la URL contiene ``usuario:contraseña@`` en el host, se reemplaza por
    ``***@host``. Las URLs sin credenciales y los valores no textuales se
    devuelven sin cambios.
    """
    if not isinstance(url, str) or not url:
        return url

    try:
        parts = urlsplit(url)
    except ValueError:
        return "***"

    if not parts.netloc or "@" not in parts.netloc:
        return url

    host = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))
