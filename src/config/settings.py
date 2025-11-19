"""
Configuration settings for the application
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

NEO4J_CONFIG = {
    "uri": os.getenv("NEO4J_URI"),
    "user": os.getenv("NEO4J_USER"),
    "password": os.getenv("NEO4J_PASSWORD"),
    "database": os.getenv("NEO4J_DATABASE", "neo4j"),
    "read_only_user": os.getenv("NEO4J_RO_USER"),
    "read_only_password": os.getenv("NEO4J_RO_PASSWORD"),
}

# Other configuration settings
CEREBAAS_CONFIG = {
    "api_key": os.getenv("CEREBRAS_API_KEY"),
    "model_id": os.getenv("CEREBRAS_MODEL_ID", "llama-3.3-70b"),
}

BUDGET_CONFIG = {
    "max_input_tokens": int(os.getenv("MAX_INPUT_TOKENS", "600000")),
    "max_output_tokens": int(os.getenv("MAX_OUTPUT_TOKENS", "120000")),
    "max_total_tokens": int(os.getenv("MAX_TOTAL_TOKENS", "700000")),
    "concurrency": int(os.getenv("CONCURRENCY", "6")),
}

CHECKPOINT_CONFIG = {
    "pg_dsn": os.getenv("CHECKPOINT_PG_DSN"),
}

GUARDRAILS_CONFIG = {
    "allowed_rel_types": os.getenv("ALLOWED_REL_TYPES", "").split(",") if os.getenv("ALLOWED_REL_TYPES") else [],
    "allowed_node_types": os.getenv("ALLOWED_NODE_TYPES", "").split(",") if os.getenv("ALLOWED_NODE_TYPES") else [],
}