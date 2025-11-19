"""
Main entry point for the Agentic Graph RAG system.
Provides a simple interface to run the pipeline and query the knowledge graph.
"""

import os
import sys
from dotenv import load_dotenv
from langsmith import uuid7
def main():
    """Main entry point with menu system"""
    load_dotenv()
    
    print("=" * 60)
    print("Agentic Graph RAG - Knowledge Graph Construction & Query")
    print("=" * 60)
    print()
    
    while True:
        print("\nAvailable Options:")
        print("1. Run Pipeline (Extract entities and build knowledge graph)")
        print("2. Chat with Knowledge Graph (Natural language queries)")
        print("3. Query Neo4j Database (Direct Cypher queries)")
        print("4. View Database Stats")
        print("5. Exit")
        print()
        
        choice = input("Enter your choice (1-5): ").strip()
        
        if choice == "1":
            run_pipeline()
        elif choice == "2":
            chat_with_graph()
        elif choice == "3":
            query_neo4j()
        elif choice == "4":
            view_stats()
        elif choice == "5":
            print("\nGoodbye!")
            sys.exit(0)
        else:
            print("\nInvalid choice. Please enter 1-5.")

def run_pipeline():
    """Run the extraction pipeline"""
    print("\n" + "=" * 60)
    print("Running Knowledge Graph Construction Pipeline")
    print("=" * 60)
    
    from src.pipeline.state import GraphState
    from src.pipeline.graph_orchestrator import build_graph
    from src.loaders.pdf_loader import load_pdf, chunk_docs
    
    # Load documents
    doc_path = input("\nEnter document path (or press Enter for default: data/sample.pdf): ").strip()
    if not doc_path:
        doc_path = "data/sample.pdf"
    
    if not os.path.exists(doc_path):
        print(f"\nError: File '{doc_path}' not found!")
        return
    
    # Show document preview to help user set appropriate research focus
    print(f"\nLoading document: {doc_path}")
    temp_doc = load_pdf(doc_path)
    doc_preview = temp_doc['text'][:300]
    print(f"\nDocument preview (first 300 chars):")
    print("-" * 60)
    print(doc_preview)
    print("-" * 60)
    
    research_focus = input("\nEnter research focus (or press Enter for default): ").strip()
    if not research_focus:
        research_focus = "Image editing datasets with instructions for color correction, object removal, and background replacement operations"
    
    print(f"\nResearch focus: {research_focus}")
    print("\nProcessing...")
    
    try:
        # Load and process
        docs = [load_pdf(doc_path)]
        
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
        
        state = init_state(research_focus, docs)
        
        # Build and run graph
        g = build_graph()
        final = g.invoke(state, config={
            "run_name": "agentic-graph-rag-v3",
            "tags": ["v3", "neo4j-write"],
            "thread_id": "pipeline-run-1"
        })
        
        # Show results
        print("\n" + "=" * 60)
        print("Pipeline Complete!")
        print("=" * 60)
        print(f"✓ Entities extracted: {len(final['final_entities'])}")
        print(f"✓ Relationships extracted: {len(final['final_relationships'])}")
        
        # Warn if results are poor
        if len(final['final_entities']) < 5:
            print("\n⚠ WARNING: Very few entities extracted!")
            print("  Possible reasons:")
            print("  1. Research focus doesn't match document content")
            print("  2. Document is too short or lacks extractable information")
            print("  3. Schema generation failed (check logs)")
            print("\n  Tip: Make sure your research focus aligns with the document preview shown above.")
        
        if final["errors"]:
            print(f"\n⚠ Errors encountered: {len(final['errors'])}")
            for err in final["errors"][:3]:
                print(f"  - {err}")
        
        print("\nData has been written to Neo4j database.")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")

def chat_with_graph():
    """Interactive chat with knowledge graph"""
    print("\n" + "=" * 60)
    print("Chat with Knowledge Graph")
    print("=" * 60)
    print("Ask questions about the extracted knowledge graph.")
    print("Type 'help' for examples, 'back' to return to main menu.\n")
    
    try:
        from langchain_neo4j import Neo4jGraph
        from langchain_neo4j.chains.graph_qa.cypher import GraphCypherQAChain
        from langchain_groq import ChatGroq
        from langchain_core.prompts import PromptTemplate
        
        # Initialize
        graph = Neo4jGraph(
            url=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USER"),
            password=os.getenv("NEO4J_PASSWORD"),
            database=os.getenv("NEO4J_DATABASE", "neo4j")
        )
        
        # Get a quick overview of what's in the database
        try:
            with graph._driver.session(database=graph._database) as session:
                # Get entity types and counts
                entity_result = session.run("""
                    MATCH (n:__Entity)
                    RETURN DISTINCT n.type as type, count(*) as count
                    ORDER BY count DESC
                    LIMIT 5
                """)
                entity_types = [(record["type"], record["count"]) for record in entity_result]
                
                # Get relationship types and counts
                rel_result = session.run("""
                    MATCH ()-[r]->()
                    RETURN type(r) as rel_type, count(*) as count
                    ORDER BY count DESC
                    LIMIT 5
                """)
                rel_types = [(record["rel_type"], record["count"]) for record in rel_result]
            
            # Show what's available
            if entity_types:
                print("📊 Database Overview:")
                print("\nEntity Types:")
                for etype, count in entity_types:
                    print(f"  • {etype}: {count}")
                
                if rel_types:
                    print("\nRelationship Types:")
                    for rtype, count in rel_types:
                        print(f"  • {rtype}: {count}")
                
                # Generate dynamic example questions based on what's in the DB
                print("\n💡 Example Questions:")
                
                # Generic questions
                print("  1. What entities are in the graph?")
                print("  2. How many relationships exist?")
                print("  3. Show me all the connections")
                
                # Type-specific questions if we have entities
                if entity_types:
                    first_type = entity_types[0][0]
                    if first_type:
                        print(f"  4. What are all the {first_type}s?")
                        print(f"  5. Tell me about {first_type}")
                
                # Relationship questions if we have relationships
                if rel_types:
                    first_rel = rel_types[0][0]
                    print(f"  6. Which entities have {first_rel} relationships?")
                
                print()
            else:
                print("⚠️  Database appears empty. Run the pipeline first (Option 1).\n")
                
        except Exception as e:
            print(f"Note: Could not fetch database overview ({e})\n")
        
        llm = ChatGroq(
            model=os.getenv("GROQ_MODEL_ID", "llama-3.3-70b-versatile"),
            temperature=0
        )
        
        # Custom Cypher prompt
        CYPHER_GENERATION_TEMPLATE = """Task: Generate a Cypher query to answer the question.
Schema: {schema}

Important Rules:
1. Use MATCH to find nodes and relationships
2. Use WHERE for filtering (not inside list comprehensions)
3. Node properties are accessed with dot notation: n.property
4. Always use RETURN to output results
5. Use labels like :Image, :Instruction, :Operation
6. Common patterns:
   - Find nodes: MATCH (n:Label) WHERE n.property = value RETURN n
   - Find relationships: MATCH (a)-[r:REL_TYPE]->(b) RETURN a, r, b
   - Count items: MATCH (n:Label) RETURN count(n)
   - Get properties: MATCH (n:Label) RETURN n.name, n.type

Question: {question}

Valid Cypher query:"""

        cypher_prompt = PromptTemplate(
            template=CYPHER_GENERATION_TEMPLATE,
            input_variables=["schema", "question"]
        )
        
        chain = GraphCypherQAChain.from_llm(
            llm=llm,
            graph=graph,
            verbose=True,
            cypher_prompt=cypher_prompt,
            validate_cypher=True,
            return_intermediate_steps=True,
            allow_dangerous_requests=True
        )
        
        while True:
            question = input("\nYour question: ").strip()
            
            if question.lower() in ['back', 'exit', 'quit']:
                break
            
            if not question:
                continue
            
            # Show help for help commands
            if question.lower() in ['help', '?', 'examples']:
                print("\n💡 Try asking questions like:")
                print("  • What entities are in the knowledge graph?")
                print("  • How many [entity type] do we have?")
                print("  • What is connected to [entity name]?")
                print("  • Show me all relationships")
                print("  • What are the properties of [entity name]?")
                print("  • Which entities are related to [concept]?")
                print("  • List all [entity type]s")
                print("  • What does [entity name] relate to?")
                continue
            
            try:
                result = chain.invoke({"query": question})
                
                print("\n" + "-" * 60)
                print("Generated Cypher:")
                if 'intermediate_steps' in result:
                    for step in result['intermediate_steps']:
                        if 'query' in step:
                            print(step['query'])
                
                print("\nAnswer:")
                print(result.get('result', 'No answer generated'))
                print("-" * 60)
                
            except Exception as e:
                print(f"\n✗ Error: {e}")
                print("Try rephrasing your question.")
    
    except ImportError as e:
        print(f"\n✗ Missing dependencies: {e}")
        print("Install with: pip install langchain-neo4j langchain-cerebras")
    except Exception as e:
        print(f"\n✗ Error connecting to Neo4j: {e}")

def query_neo4j():
    """Execute direct Cypher queries"""
    print("\n" + "=" * 60)
    print("Direct Neo4j Query Interface")
    print("=" * 60)
    print("Enter Cypher queries directly. Type 'back' to return.\n")
    
    try:
        from neo4j import GraphDatabase
        
        driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
        )
        
        print("Example queries:")
        print("  MATCH (n) RETURN count(n)")
        print("  MATCH (n:Image) RETURN n.name LIMIT 5")
        print("  MATCH (a)-[r]->(b) RETURN type(r), count(r)")
        print()
        
        while True:
            query = input("\nCypher query: ").strip()
            
            if query.lower() in ['back', 'exit', 'quit']:
                break
            
            if not query:
                continue
            
            try:
                with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
                    result = session.run(query)
                    records = list(result)
                    
                    if not records:
                        print("No results returned.")
                    else:
                        print(f"\nResults ({len(records)} rows):")
                        print("-" * 60)
                        for i, record in enumerate(records[:20], 1):
                            print(f"{i}. {dict(record)}")
                        if len(records) > 20:
                            print(f"... and {len(records) - 20} more rows")
                        print("-" * 60)
            
            except Exception as e:
                print(f"\n✗ Query error: {e}")
        
        driver.close()
    
    except Exception as e:
        print(f"\n✗ Error connecting to Neo4j: {e}")

def view_stats():
    """View database statistics"""
    print("\n" + "=" * 60)
    print("Database Statistics")
    print("=" * 60)
    
    try:
        from neo4j import GraphDatabase
        
        driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
        )
        
        with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
            # Total nodes
            result = session.run("MATCH (n) RETURN count(n) as count")
            total_nodes = result.single()["count"]
            
            # Total relationships
            result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
            total_rels = result.single()["count"]
            
            # Node types
            result = session.run("MATCH (n) RETURN labels(n) as labels, count(n) as count ORDER BY count DESC")
            node_types = list(result)
            
            # Relationship types
            result = session.run("MATCH ()-[r]->() RETURN type(r) as type, count(r) as count ORDER BY count DESC")
            rel_types = list(result)
            
            print(f"\nTotal Nodes: {total_nodes}")
            print(f"Total Relationships: {total_rels}")
            
            if node_types:
                print("\nNode Types:")
                for record in node_types:
                    labels = record["labels"]
                    label_str = ":".join(labels) if labels else "No Label"
                    print(f"  {label_str}: {record['count']}")
            
            if rel_types:
                print("\nRelationship Types:")
                for record in rel_types:
                    print(f"  {record['type']}: {record['count']}")
        
        driver.close()
        
    except Exception as e:
        print(f"\n✗ Error: {e}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        sys.exit(1)
