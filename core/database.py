# core/database.py
import os
import sqlite3
from typing import Dict, Any

import pandas as pd


class DatabaseManager:
    """
    DatabaseManager for a SQLite database.

    - Path safe
    - Read-only connection (mode=ro)
    - Allows ONLY SELECT / WITH
    - Errors returned as DataFrame with column 'error'
    """

    def __init__(self, db_path: str):
        self.db_path = os.path.abspath(db_path)

        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"SQLite database not found: {self.db_path}")

        normalized = self.db_path.replace("\\", "/")
        self._sqlite3_ro_uri = f"file:{normalized}?mode=ro"

        # Single read-only connection used everywhere (pandas reads + metadata)
        self.connection = sqlite3.connect(
            self._sqlite3_ro_uri,
            uri=True,
            check_same_thread=False,
        )

    def execute_query(self, sql_query: str) -> pd.DataFrame:
        """
        Execute ONLY SELECT / WITH queries.
        Returns DataFrame with column 'error' on failure.
        """
        try:
            if not sql_query or not str(sql_query).strip():
                return pd.DataFrame({"error": ["SQL Error: empty query"]})

            q = str(sql_query).strip()
            q_upper = q.upper()

            forbidden = [
                "DROP", "DELETE", "INSERT", "UPDATE", "ALTER",
                "CREATE", "ATTACH", "DETACH", "PRAGMA", "VACUUM",
                "REINDEX", "REPLACE"
            ]
            if any(tok in q_upper for tok in forbidden):
                return pd.DataFrame({"error": ["SQL Error: forbidden statement"]})

            if not q_upper.startswith(("SELECT", "WITH")):
                return pd.DataFrame({"error": ["SQL Error: only SELECT/WITH allowed"]})

            return pd.read_sql_query(q, self.connection)

        except Exception as e:
            return pd.DataFrame({"error": [f"SQL Error: {str(e)}"]})

    def get_table_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns table → columns/types metadata.
        """
        info: Dict[str, Dict[str, Any]] = {}

        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%';",
            self.connection,
        )

        for table in tables["name"].tolist():
            cols = pd.read_sql_query(f"PRAGMA table_info('{table}')", self.connection)
            info[table] = {
                "columns": cols["name"].tolist(),
                "types": dict(zip(cols["name"], cols["type"])),
            }

        return info

    def close(self) -> None:
        try:
            if self.connection:
                self.connection.close()
        except Exception:
            pass
