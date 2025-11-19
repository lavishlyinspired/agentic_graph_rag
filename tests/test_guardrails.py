from src.pipeline.guardrails import sanitize_label, sanitize_rel, validate_cypher_readonly, enforce_schema_allowlist

def test_sanitize_label():
    assert sanitize_label("A-B C") == "A_B_C"

def test_validate_cypher_readonly_blocks_writes():
    ok, _ = validate_cypher_readonly("MATCH (n) RETURN n;")
    assert ok
    ok2, _ = validate_cypher_readonly("MERGE (n:X {id:1})")
    assert not ok2

def test_enforce_allowlist():
    nts, rts = enforce_schema_allowlist(["Dataset"], ["HAS_EDIT_INSTRUCTION"])
    assert nts == ["Dataset"] and rts == ["HAS_EDIT_INSTRUCTION"]
