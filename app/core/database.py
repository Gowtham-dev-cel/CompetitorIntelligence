import psycopg2
from psycopg2.extras import RealDictCursor
from app.core.config import settings

def get_connection():
    return psycopg2.connect(
        host=settings.db_host,
        port=settings.db_port,
        user=settings.db_user,
        password=settings.db_password,
        dbname=settings.db_name,
        sslmode=settings.db_ssl_mode,
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=5,
    )


def get_cursor(conn):
    return conn.cursor(cursor_factory=RealDictCursor)
