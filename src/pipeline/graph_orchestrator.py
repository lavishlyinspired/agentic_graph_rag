import os, time, json, pathlib
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)
# Always use MemorySaver for simplicity - PostgresSaver requires connection management
CHECKPOINTER = MemorySaver()
logger.info("Using MemorySaver checkpointer")

from .state import GraphState
from .agents import analyze_schema, run_extractor_on_chunk, merge_entities, optimize_graph
from .persist import write_to_neo4j

def node_analyze(state: GraphState) -> GraphState:
    logger.info("[ANALYZE] Starting schema analysis...")
    print("[ANALYZE] Starting schema analysis...")
    result = analyze_schema(state)
    schema = result.get("analyzed_schema")
    if schema:
        logger.info(f"[ANALYZE] Schema created: {len(schema.entity_types)} entity types, {len(schema.relationship_types)} relationship types")
        logger.info(f"[ANALYZE] Entity types: {[e.name for e in schema.entity_types]}")
        logger.info(f"[ANALYZE] Relationship types: {[r.name for r in schema.relationship_types]}")
    return result

def node_extract(state: GraphState) -> GraphState:
    logger.info(f"[EXTRACT] Starting extraction on {len(state['chunks'])} chunks...")
    outs = []; schema = state["analyzed_schema"]
    
    # Check if schema is empty
    if not schema or (not schema.entity_types and not schema.relationship_types):
        logger.error("[EXTRACT] ERROR: Schema is empty! No entity or relationship types defined.")
        logger.error("[EXTRACT] This usually means the research focus doesn't match the document content.")
        state["errors"].append("Empty schema - research focus may not match document content")
        return state
    
    max_workers = int(os.getenv("CONCURRENCY", "6"))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(run_extractor_on_chunk, ch, schema) for ch in state["chunks"]]
        for f in as_completed(futs):
            try:
                result = f.result()
                outs.append(result)
                logger.debug(f"[EXTRACT] Chunk {result.chunk_index}: {len(result.entities)} entities, {len(result.relationships)} relationships")
            except Exception as e:
                logger.error(f"[EXTRACT] Error processing chunk: {e}")
                state["errors"].append(str(e))
    state["extractions"] = sorted(outs, key=lambda o: o.chunk_index)
    total_entities = sum(len(ex.entities) for ex in state["extractions"])
    total_rels = sum(len(ex.relationships) for ex in state["extractions"])
    logger.info(f"[EXTRACT] Extraction complete: {total_entities} total entities, {total_rels} total relationships across {len(state['extractions'])} chunks")
    
    # Warn if extraction yielded very few results
    if total_entities < 3 and len(state['chunks']) > 0:
        logger.warning(f"[EXTRACT] WARNING: Only {total_entities} entities extracted from {len(state['chunks'])} chunks!")
        logger.warning(f"[EXTRACT] Research focus: '{state['research_focus']}'")
        logger.warning("[EXTRACT] The research focus may not match the document content.")
        logger.warning(f"[EXTRACT] Document preview: {state['chunks'][0]['text'][:200]}...")
    
    return state

def node_merge(state: GraphState) -> GraphState:
    logger.info("[MERGE] Starting entity merging...")
    result = merge_entities(state)
    merged = result.get("merged")
    if merged:
        logger.info(f"[MERGE] Merge complete: {len(merged.canonical_entities)} canonical entities")
        logger.info(f"[MERGE] Entity ID mappings: {len(merged.entity_id_map)} mappings created")
    return result

def node_optimize(state: GraphState) -> GraphState:
    logger.info("[OPTIMIZE] Starting graph optimization...")
    result = optimize_graph(state)
    logger.info(f"[OPTIMIZE] Optimization complete: {len(result['final_entities'])} final entities, {len(result['final_relationships'])} final relationships")
    if result.get("optimized"):
        logger.info(f"[OPTIMIZE] Kept {len(result['optimized'].kept_relationships)} relationships, removed {len(result['optimized'].removed_relationships)} relationships")
    return result

def node_human_review(state: GraphState) -> GraphState:
    removed = state["optimized"].removed_relationships if state.get("optimized") else []
    if len(removed) >= 100:
        logger.warning(f"[HUMAN REVIEW] Optimizer removed {len(removed)} relationships - approval required")
        print(f"\n{'='*60}")
        print("⚠️  HUMAN REVIEW REQUIRED")
        print(f"{'='*60}")
        print(f"\nThe optimizer removed {len(removed)} relationships.")
        print("\nRemoved relationships:")
        for i, rel in enumerate(removed[:5], 1):
            print(f"  {i}. {rel.type}: {rel.source_id} -> {rel.target_id}")
            if rel.rationale:
                print(f"     Reason: {rel.rationale}")
        if len(removed) > 5:
            print(f"  ... and {len(removed) - 5} more")
        
        print(f"\nTo approve and continue:")
        print(f"  1. Review the removed relationships above")
        print(f"  2. Create file: data/hil_approval.json")
        print(f"  3. Content: {{'approve': true}}")
        print(f"\nOr press Ctrl+C to cancel.")
        print(f"\nWaiting for approval (timeout: 10 minutes)...\n")
        
        state["errors"].append("HIL_REQUIRED: Optimizer removed many relationships; awaiting approval.")
        path = pathlib.Path("data/hil_approval.json")
        
        for i in range(600):
            if path.exists():
                try:
                    if json.loads(path.read_text()).get("approve"):
                        path.unlink(missing_ok=True)
                        logger.info("[HUMAN REVIEW] Approval received, continuing pipeline")
                        print("\n✓ Approval received! Continuing...\n")
                        break
                except Exception:
                    pass
            if i % 10 == 0 and i > 0:  # Progress indicator every 10 seconds
                print(f"  Still waiting... ({i}s elapsed)")
            time.sleep(1)
        else:
            logger.error("[HUMAN REVIEW] Timeout waiting for approval")
            print("\n✗ Timeout! Pipeline cannot continue without approval.")
    else:
        logger.info(f"[HUMAN REVIEW] No approval needed - only {len(removed)} relationships removed")
    return state

def node_write(state: GraphState) -> GraphState:
    logger.info(f"[WRITE] Writing {len(state['final_entities'])} entities and {len(state['final_relationships'])} relationships to Neo4j...")
    write_to_neo4j(
        os.environ["NEO4J_URI"], os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"],
        state["final_entities"], state["final_relationships"], 
        os.environ.get("NEO4J_DATABASE", "neo4j")
    )
    logger.info("[WRITE] Successfully wrote to Neo4j")
    return state

def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("analyze", node_analyze)
    builder.add_node("extract", node_extract)
    builder.add_node("merge", node_merge)
    builder.add_node("optimize", node_optimize)
    builder.add_node("human_review", node_human_review)
    builder.add_node("write", node_write)

    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "extract")
    builder.add_edge("extract", "merge")
    builder.add_edge("merge", "optimize")
    builder.add_edge("optimize", "human_review")
    builder.add_edge("human_review", "write")
    builder.add_edge("write", END)
    return builder.compile(checkpointer=CHECKPOINTER)
