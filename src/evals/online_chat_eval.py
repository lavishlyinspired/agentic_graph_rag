import os, uuid
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_cerebras import ChatCerebras
from langsmith import Client
from langsmith import uuid7

def build_chain():
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"].replace("bolt://", "neo4j://"),
        username=os.environ.get("NEO4J_RO_USER", os.environ["NEO4J_USER"]),
        password=os.environ.get("NEO4J_RO_PASSWORD", os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    llm = ChatCerebras(model=os.getenv("CEREBRAS_MODEL_ID", "llama-3.3-70b"), temperature=0)
    return GraphCypherQAChain.from_llm(llm=llm, graph=graph, verbose=True, allow_dangerous_requests=False)

def run_conversation(turns):
    load_dotenv()
    client = Client()
    chain = build_chain()
    session_id = f"agr-chat-{uuid.uuid4()}"
    results = []
    for i, user_q in enumerate(turns, start=1):
        cfg = {"metadata": {"session_id": session_id, "turn": i}}
        out = chain.invoke({"query": user_q}, config=cfg, return_only_outputs=False)
        text = out.get("result")
        if out.get("__run", {}).get("id"):
            client.create_feedback(
                run_id=out["__run"]["id"], key="length_ok",
                score=1.0 if text and len(text) < 2000 else 0.5,
                comment="Auto heuristic: prefer concise answers",
            )
        results.append(text)
    return results

if __name__ == "__main__":
    convo = [
        "Show top 5 operation types by frequency.",
        "For the top operation, list datasets connected to it.",
        "Count relationships between that operation and edit instructions.",
    ]
    print("\n\n".join(run_conversation(convo)))
