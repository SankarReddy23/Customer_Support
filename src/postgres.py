"""PostgreSQL adapter for the parameterized operations used by the local jobs."""
import psycopg


class Postgres:
    """Expose shared DB operations while retaining psycopg transactions."""

    def __init__(self, connection: psycopg.Connection):
        self.connection = connection

    def execute(self, sql: str, params: tuple = ()) -> psycopg.Cursor:
        """Execute one bound statement."""
        return self.connection.execute(sql.replace("?", "%s"), params)

    def executemany(self, sql: str, rows) -> psycopg.Cursor:
        """Insert a batch within the caller's transaction."""
        cursor = self.connection.cursor()
        cursor.executemany(sql.replace("?", "%s"), rows)
        return cursor

    def cursor(self) -> psycopg.Cursor:
        """Supply the DB-API cursor used by tabular readers."""
        return self.connection.cursor()
