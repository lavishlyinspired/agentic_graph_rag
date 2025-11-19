"""
Neo4j Connection Manager
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neo4j import GraphDatabase
from config.settings import NEO4J_CONFIG

class Neo4jConnection:
    def __init__(self, uri=None, user=None, password=None, database=None, lazy: bool = True):
        # Load from provided args or environment-backed config
        self.uri = uri or NEO4J_CONFIG.get("uri")
        self.user = user or NEO4J_CONFIG.get("user")
        self.password = password or NEO4J_CONFIG.get("password")
        self.database = database or NEO4J_CONFIG.get("database") or "neo4j"
        self.driver = None
        if not lazy:
            self._ensure_driver()
            self._initialize_database()

    def _ensure_driver(self):
        if self.driver:
            return
        if not self.uri:
            raise RuntimeError("NEO4J_URI is not set. Ensure environment variables are loaded (.env for dev) before importing database.")
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        """Close the database connection"""
        if self.driver:
            self.driver.close()
            self.driver = None

    def get_session(self):
        """Get a database session"""
        self._ensure_driver()
        return self.driver.session(database=self.database)

    def test_connection(self):
        """Test the database connection"""
        try:
            with self.get_session() as session:
                result = session.run("RETURN 'Connection test successful' AS message")
                record = result.single()
                return True, record['message']
        except Exception as e:
            return False, str(e)