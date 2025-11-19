from src.pipeline.guardrails import sanitize_label, sanitize_rel

def test_sanitize_rel_label():
    assert sanitize_rel("HAS EDIT") == "HAS_EDIT"
    assert sanitize_label("Edit-Op") == "Edit_Op"
