import os, time, json, pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
try:
    from langgraph.checkpoint.postgres import PostgresSaver
    CHECKPOINTER = PostgresSaver(os.getenv("CHECKPOINT_PG_DSN")) if os.getenv("CHECKPOINT_PG_DSN") else MemorySaver()
except Exception:
    CHECKPOINTER = MemorySaver()

from .state import GraphState
from .agents import analyze_schema, run_extractor_on_chunk, merge_entities, optimize_graph
from .persist import write_to_neo4j

def node_analyze(state: GraphState) -> GraphState: return analyze_schema(state)

def node_extract(state: GraphState) -> GraphState:
    outs = []; schema = state["analyzed_schema"]
    max_workers = int(os.getenv("CONCURRENCY", "6"))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(run_extractor_on_chunk, ch, schema) for ch in state["chunks"]]
        for f in as_completed(futs):
            try: outs.append(f.result())
            except Exception as e: state["errors"].append(str(e))
    state["extractions"] = sorted(outs, key=lambda o: o.chunk_index)
    return state

def node_merge(state: GraphState) -> GraphState: return merge_entities(state)

def node_optimize(state: GraphState) -> GraphState: return optimize_graph(state)

def node_human_review(state: GraphState) -> GraphState:
    removed = state["optimized"].removed_relationships if state.get("optimized") else []
    if len(removed) >= 3:
        state["errors"].append("HIL_REQUIRED: Optimizer removed many relationships; awaiting approval.")
        path = pathlib.Path("data/hil_approval.json")
        for _ in range(600):
            if path.exists():
                try:
                    if json.loads(path.read_text()).get("approve"):
                        path.unlink(missing_ok=True)
                        break
                except Exception:
                    pass
            time.sleep(1)
    return state

def node_write(state: GraphState) -> GraphState:
    write_to_neo4j(
        os.environ["NEO4J_URI"], os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"],
        state["final_entities"], state["final_relationships"]
    )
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
