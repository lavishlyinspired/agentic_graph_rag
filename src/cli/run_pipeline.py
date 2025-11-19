import os
import logging
from dotenv import load_dotenv
from src.pipeline.state import GraphState
from src.pipeline.graph_orchestrator import build_graph
from src.loaders.pdf_loader import load_pdf, chunk_docs

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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
    
    logger.info("Loading documents...")
    docs = [load_pdf("data/sample_content.txt")]
    logger.info(f"Loaded {len(docs)} document(s)")
    for doc in docs:
        logger.info(f"  Document ID: {doc['id']}, Text length: {len(doc.get('text', ''))} chars")
    
    logger.info("Initializing state...")
    state = init_state("Image editing datasets with instructions for color correction, object removal, and background replacement operations", docs)
    logger.info(f"Created {len(state['chunks'])} chunks")
    
    logger.info("Building and invoking graph...")
    g = build_graph()
    final = g.invoke(state, config={
        "run_name": "agentic-graph-rag-v3", 
        "tags": ["v3","neo4j-write"],
        "thread_id": "pipeline-run-1"
    })
    
    logger.info(f"Pipeline complete: Entities={len(final['final_entities'])}, Rels={len(final['final_relationships'])}")
    print(f"Entities={len(final['final_entities'])}  Rels={len(final['final_relationships'])}")
    if final["errors"]:
        logger.error(f"Errors encountered: {final['errors']}")
        print("Errors:", final["errors"])
