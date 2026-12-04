import os
import unittest
from unittest.mock import patch

from src.db import get_db_connection


class DbConnectionTests(unittest.TestCase):
    def test_uses_database_url_when_configured(self) -> None:
        url = "postgresql://neondb_owner:pw@ep-test.ap-southeast-1.aws.neon.tech/neondb?sslmode=require"
        with patch.dict(os.environ, {"DATABASE_URL": url, "DB_HOST": "postgres"}, clear=True):
            with patch("src.db.psycopg2.connect") as mock_connect:
                get_db_connection()
                mock_connect.assert_called_once_with(url)

    def test_adds_sslmode_for_neon_url_without_query(self) -> None:
        url = "postgresql://neondb_owner:pw@ep-test.ap-southeast-1.aws.neon.tech/neondb"
        with patch.dict(os.environ, {"DATABASE_URL": url}, clear=True):
            with patch("src.db.psycopg2.connect") as mock_connect:
                get_db_connection()
                mock_connect.assert_called_once_with(url, sslmode="require")

    def test_uses_host_vars_without_ssl_for_local_postgres(self) -> None:
        env = {
            "DB_HOST": "localhost",
            "DB_PORT": "5433",
            "DB_USERNAME": "vetclinic",
            "DB_PASSWORD": "secret",
            "DB_DATABASE": "veterinary_clinic",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("src.db.psycopg2.connect") as mock_connect:
                get_db_connection()
                mock_connect.assert_called_once_with(
                    host="localhost",
                    port=5433,
                    user="vetclinic",
                    password="secret",
                    dbname="veterinary_clinic",
                )

    def test_enables_sslmode_for_neon_host_or_db_ssl(self) -> None:
        env = {
            "DB_HOST": "ep-test.ap-southeast-1.aws.neon.tech",
            "DB_PORT": "5432",
            "DB_USERNAME": "neondb_owner",
            "DB_PASSWORD": "secret",
            "DB_DATABASE": "neondb",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("src.db.psycopg2.connect") as mock_connect:
                get_db_connection()
                mock_connect.assert_called_once_with(
                    host="ep-test.ap-southeast-1.aws.neon.tech",
                    port=5432,
                    user="neondb_owner",
                    password="secret",
                    dbname="neondb",
                    sslmode="require",
                )


if __name__ == "__main__":
    unittest.main()
