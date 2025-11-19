import os, re
from typing import Dict, List, Tuple

_ALNUM_US = re.compile(r'[^A-Za-z0-9_]')
WRITE_KEYWORDS = re.compile(r"(merge|create|delete|set|remove|load csv|call db\.)", re.I)

def sanitize_label(name: str) -> str:
    return _ALNUM_US.sub("_", name or "Unknown")

def sanitize_rel(name: str) -> str:
    return _ALNUM_US.sub("_", name or "RELATED_TO")

def load_allowlist(env_key: str) -> List[str]:
    raw = os.getenv(env_key, "")
    return [sanitize_label(x.strip()) for x in raw.split(",") if x.strip()]

ALLOWED_NODE_TYPES = set(load_allowlist("ALLOWED_NODE_TYPES"))
ALLOWED_REL_TYPES  = set(load_allowlist("ALLOWED_REL_TYPES"))

def enforce_schema_allowlist(node_types: List[str], rel_types: List[str]) -> Tuple[List[str], List[str]]:
    nt = [t for t in node_types if not ALLOWED_NODE_TYPES or sanitize_label(t) in ALLOWED_NODE_TYPES]
    rt = [t for t in rel_types  if not ALLOWED_REL_TYPES  or sanitize_rel(t)  in ALLOWED_REL_TYPES]
    return nt, rt

PII_REGEXES = [
    re.compile(r"\d{12}"),
    re.compile(r"[A-Z]{5}\d{4}[A-Z]"),
    re.compile(r"\d{10}"),
    re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I),
]

def redact_pii(props: Dict) -> Dict:
    redacted = {}
    for k, v in props.items():
        if isinstance(v, str):
            sv = v
            for rx in PII_REGEXES:
                sv = rx.sub("[REDACTED]", sv)
            redacted[k] = sv
        else:
            redacted[k] = v
    return redacted

def validate_cypher_readonly(query: str) -> Tuple[bool, str]:
    if WRITE_KEYWORDS.search(query):
        return False, "Blocked potentially mutating Cypher."
    return True, ""
