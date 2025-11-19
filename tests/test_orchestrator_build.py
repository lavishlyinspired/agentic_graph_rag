from src.pipeline.graph_orchestrator import build_graph

def test_graph_builds():
    g = build_graph()
    assert g is not None
