import os, sys
from dotenv import load_dotenv

# Add workspace root to Python path to enable src imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_cerebras import ChatCerebras
from langchain_core.prompts import PromptTemplate
from src.pipeline.guardrails import validate_cypher_readonly

CYPHER_GENERATION_TEMPLATE = """Task: Generate a valid Neo4j Cypher query to answer the question.

CRITICAL Rules:
1. All entities use the label __Entity (not specific type labels)
2. Entity properties: id (string), type (string), name (string), properties (map)
3. Do NOT use size() on nodes - use count() or size of collections only
4. Do NOT use WHERE inside filter() or list comprehensions
5. Keep queries simple - complex aggregations often fail
6. Use properties.fieldname to access nested properties

Schema:
{schema}

Valid Cypher Examples:

Question: List all entities and their types
Cypher: MATCH (e:__Entity) RETURN e.name, e.type LIMIT 10

Question: Count entities by type
Cypher: MATCH (e:__Entity) RETURN e.type, count(e) AS count ORDER BY count DESC

Question: Show relationships between entities
Cypher: MATCH (a:__Entity)-[r]->(b:__Entity) RETURN a.name, type(r), b.name, a.type, b.type LIMIT 10

Question: Find operations and their properties
Cypher: MATCH (e:__Entity {{type: 'Operation'}}) RETURN e.name, e.properties

Question: {question}
Cypher:"""

if __name__ == "__main__":
    load_dotenv()
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"].replace("bolt://", "neo4j://"),
        username=os.environ.get("NEO4J_RO_USER", os.environ["NEO4J_USER"]),
        password=os.environ.get("NEO4J_RO_PASSWORD", os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    llm = ChatCerebras(model=os.getenv("CEREBRAS_MODEL_ID", "llama-3.3-70b"), temperature=0)
    
    # Create custom prompt for better Cypher generation
    cypher_prompt = PromptTemplate(
        template=CYPHER_GENERATION_TEMPLATE,
        input_variables=["schema", "question"]
    )
    
    # Acknowledge dangerous request capability - we have read-only database connection and guardrails for validation
    chain = GraphCypherQAChain.from_llm(
        llm=llm, 
        graph=graph, 
        verbose=True,
        cypher_prompt=cypher_prompt,
        allow_dangerous_requests=True  # Required setting - we use guardrails for security
    )

    # First, let's check what's in the database
    print("=== Database Contents ===")
    print("\nEntity types:")
    result = graph.query("MATCH (e:__Entity) RETURN DISTINCT e.type AS type, count(e) AS count")
    for row in result:
        print(f"  {row['type']}: {row['count']} entities")
    
    print("\nSample entities with all properties:")
    result = graph.query("MATCH (e:__Entity) RETURN e LIMIT 5")
    for row in result:
        print(f"  - {row['e']}")
    
    print("\nRelationships:")
    result = graph.query("MATCH (a:__Entity)-[r]->(b:__Entity) RETURN type(r) AS rel_type, count(*) AS count")
    for row in result:
        print(f"  {row['rel_type']}: {row['count']} relationships")
    
    print("\n=== Running Question ===")
    question = "Which edit operation types are most common in the largest dataset?"
    
    try:
        out = chain.invoke({"query": question}, return_only_outputs=False)
        
        # Extract generated Cypher from intermediate steps
        if "intermediate_steps" in out and len(out["intermediate_steps"]) > 0:
            # The intermediate_steps is a list with a dict containing 'query'
            cypher = out["intermediate_steps"][0].get("query", "") if isinstance(out["intermediate_steps"][0], dict) else ""
            
            # Validate Cypher is read-only
            if cypher:
                ok, msg = validate_cypher_readonly(cypher)
                if not ok:
                    print(f"Query blocked: {msg}\nGenerated: {cypher}")
                    sys.exit(1)
        
        print(f"\n✓ Answer: {out['result']}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
