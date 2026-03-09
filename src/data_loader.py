"""
data_loader.py
--------------
Responsible for loading data from the SQLite database.
Centralises all database access so the rest of the pipeline
never has to think about SQL or connection management.
"""

import logging
import sqlite3
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """Load raw data from the online_shopping SQLite database."""

    def __init__(self, db_path: str, table_name: str = "online_shopping"):
        self.db_path = Path(db_path)
        self.table_name = table_name
        self._validate_db_path()

    def _validate_db_path(self) -> None:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found at '{self.db_path}'. "
                "Place online_shopping.db inside the data/ folder."
            )

    def load(self) -> pd.DataFrame:
        """
        Fetch all rows from the configured table.

        Returns
        -------
        pd.DataFrame
            Raw, unprocessed data from the database.
        """
        logger.info("Connecting to database: %s", self.db_path)
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql(f"SELECT * FROM {self.table_name}", conn)
        finally:
            conn.close()

        logger.info(
            "Loaded %d rows x %d columns from table '%s'",
            df.shape[0],
            df.shape[1],
            self.table_name,
        )
        return df
