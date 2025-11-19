import os
from dotenv import load_dotenv
from src.pipeline.state import GraphState
from src.pipeline.graph_orchestrator import build_graph
from src.loaders.pdf_loader import load_pdf, chunk_docs

def init_state(research_focus: str, docs) -> GraphState:
    return {
        "research_focus": research_focus,
        "user_entity_types": [],
        "user_relationship_types": [],
        "analyzed_schema": None,
        "docs": docs,
        "chunks": chunk_docs(docs),
        "extractions": [],
        "merged": None,
        "optimized": None,
        "final_entities": [],
        "final_relationships": [],
        "errors": []
    }

if __name__ == "__main__":
    load_dotenv()
    os.makedirs("data", exist_ok=True)
    docs = [load_pdf("data/sample.pdf")]
    state = init_state("Image edit instruction datasets and operations", docs)
    g = build_graph()
    final = g.invoke(state, config={"run_name": "agentic-graph-rag-v3", "tags": ["v3","neo4j-write"]})
    print(f"Entities={len(final['final_entities'])}  Rels={len(final['final_relationships'])}")
    if final["errors"]:
        print("Errors:", final["errors"])
