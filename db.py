"""
Reusable database connection utilities.
Provides a context manager and a simple helper so every route doesn't
repeat the connect / cursor / close boilerplate.
"""

import mysql.connector
from mysql.connector import Error
import config


def get_db_connection():
    """Return a MySQL connection using centralized config, or None on failure."""
    try:
        connection = mysql.connector.connect(**config.MYSQL_CONFIG)
        return connection
    except Error as e:
        print(f"Error connecting to MySQL: {e}")
        return None


class DatabaseConnection:
    """Context manager for safe DB access.

    Usage:
        with DatabaseConnection() as (conn, cursor):
            cursor.execute("SELECT ...")
            rows = cursor.fetchall()

    The connection and cursor are automatically closed on exit,
    and any uncommitted transaction is rolled back on error.
    """

    def __init__(self, dictionary=False):
        self.dictionary = dictionary
        self.conn = None
        self.cursor = None

    def __enter__(self):
        self.conn = get_db_connection()
        if self.conn is None:
            raise ConnectionError("Could not connect to the MySQL database")
        self.cursor = self.conn.cursor(dictionary=self.dictionary)
        return self.conn, self.cursor

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cursor:
            self.cursor.close()
        if self.conn:
            if exc_type:
                self.conn.rollback()
            self.conn.close()
        return False  # do not suppress exceptions
