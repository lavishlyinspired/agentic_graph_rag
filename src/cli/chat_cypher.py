import os, sys
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_cerebras import ChatCerebras
from src.pipeline.guardrails import validate_cypher_readonly

if __name__ == "__main__":
    load_dotenv()
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"].replace("bolt://", "neo4j://"),
        username=os.environ.get("NEO4J_RO_USER", os.environ["NEO4J_USER"]),
        password=os.environ.get("NEO4J_RO_PASSWORD", os.environ["NEO4J_PASSWORD"]),
    )
    llm = ChatCerebras(model=os.getenv("CEREBRAS_MODEL_ID", "llama-3.3-70b"), temperature=0)
    chain = GraphCypherQAChain.from_llm(llm=llm, graph=graph, verbose=True, allow_dangerous_requests=False)

    question = "Which edit operation types are most common in the largest dataset?"
    out = chain({"query": question}, return_only_outputs=False)
    cypher = out["intermediate_steps"]["generated_cypher"]
    ok, msg = validate_cypher_readonly(cypher)
    if not ok:
        print(f"Query blocked: {msg}
Generated:
{cypher}")
        sys.exit(1)
    print(out["result"])
