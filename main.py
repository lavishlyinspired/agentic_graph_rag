"""
Main entry point for the Agentic Graph RAG system.
Provides a simple interface to run the pipeline and query the knowledge graph.
"""

import os
import sys
import logging
from dotenv import load_dotenv
from langsmith import uuid7

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Console output
        logging.FileHandler('agentic_graph_rag.log', encoding='utf-8')  # File output
    ]
)
logger = logging.getLogger(__name__)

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
    doc_preview = temp_doc['text'][:500]
    print(f"\nDocument preview (first 500 chars):")
    print("-" * 60)
    print(doc_preview)
    print("-" * 60)
    
    print("\nTip: The research focus helps guide what entities and relationships to extract.")
    print("Examples:")
    print("  - For research papers: 'Research methodologies and findings'")
    print("  - For technical docs: 'System architecture and components'") 
    print("  - For business docs: 'Business processes and stakeholders'")
    print("  - For any content: 'Key concepts and relationships'\n")
    
    research_focus = input("Enter research focus (or press Enter to auto-detect from content): ").strip()
    if not research_focus:
        # Auto-generate research focus from document preview
        research_focus = "Extract and analyze the key concepts, entities, processes, and relationships described in this document"
        print(f"\nUsing auto-detected focus: '{research_focus}'")
    else:
        print(f"\nResearch focus: {research_focus}")
    
    print("\nProcessing...")
    
    try:
        # Load and process
        docs = [load_pdf(doc_path)]
        print("loading document...")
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
        
        # Show chunking info
        if state['chunks']:
            chunker_type = state['chunks'][0].get('chunker', 'unknown')
            print(f"\n📄 Document Processing:")
            print(f"  • Chunks created: {len(state['chunks'])}")
            print(f"  • Chunking method: {chunker_type}")
        
        # Build and run graph
        g = build_graph()
        final = g.invoke(state, config={
            "run_name": "agentic-graph-rag-v3",
            "tags": ["v3", "neo4j-write"],
            "thread_id": "pipeline-run-1"
        })
        print("\nProcessing complete...")
        
        # Show generated schema
        if final.get("analyzed_schema"):
            schema = final["analyzed_schema"]
            print(f"\n📐 Generated Schema:")
            print(f"  • Entity types defined: {len(schema.entity_types)}")
            if schema.entity_types:
                print(f"    → {', '.join([e.name for e in schema.entity_types[:10]])}")
                if len(schema.entity_types) > 10:
                    print(f"    → ... and {len(schema.entity_types) - 10} more")
            print(f"  • Relationship types defined: {len(schema.relationship_types)}")
            if schema.relationship_types:
                print(f"    → {', '.join([r.name for r in schema.relationship_types[:10]])}")
                if len(schema.relationship_types) > 10:
                    print(f"    → ... and {len(schema.relationship_types) - 10} more")
        
        # Get token usage statistics
        try:
            from src.pipeline.agents import get_budget_usage
            usage = get_budget_usage()
            print(f"\n📊 Token Usage:")
            print(f"  • Input tokens: {usage['input']:,}")
            print(f"  • Output tokens: {usage['output']:,}")
            print(f"  • Total tokens: {usage['total']:,}")
        except Exception as e:
            pass  # Budget reporting is optional
        
        # Show results
        print("\n" + "=" * 60)
        print("Pipeline Complete!")
        print("=" * 60)
        print(f"✓ Entities extracted: {len(final['final_entities'])}")
        print(f"✓ Relationships extracted: {len(final['final_relationships'])}")
        
        # Show extracted entity types for reference
        if final['final_entities']:
            entity_types = {}
            for e in final['final_entities']:
                entity_types[e.type] = entity_types.get(e.type, 0) + 1
            print(f"\n📋 Entity types found: {len(entity_types)}")
            for etype, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:10]:
                print(f"  • {etype}: {count}")
        
        # Warn if results are poor
        if len(final['final_entities']) < 5:
            print("\n⚠ WARNING: Very few entities extracted!")
            print("  Possible reasons:")
            print("  1. Research focus doesn't match document content")
            print("  2. Document is too short or lacks extractable information")
            print("  3. Try running again without specifying research focus (auto-detect)")
            print("  4. Check that your PDF has readable text content")
        
        if final["errors"]:
            print(f"\n⚠ Errors encountered: {len(final['errors'])}")
            for err in final["errors"][:3]:
                print(f"  - {err}")
        
        # Show guardrails status
        print(f"\n🛡️ Security & Guardrails:")
        print(f"  • PII redaction: Active (emails, phone numbers, IDs)")
        print(f"  • Schema allowlist: {'Active' if os.getenv('ALLOWED_NODE_TYPES') or os.getenv('ALLOWED_REL_TYPES') else 'Disabled (allowing all types)'}")
        print(f"  • Token budget limit: {int(os.getenv('MAX_TOTAL_TOKENS', '700000')):,} tokens")
        
        print("\n✓ Data has been written to Neo4j database.")
        print("  You can now use Option 2 to chat with the knowledge graph!")
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n✗ Error: {error_msg}")
        
        # Provide helpful guidance for common errors
        if "rate_limit_exceeded" in error_msg or "429" in error_msg:
            print("\n⚠️  Rate Limit Exceeded!")
            print("   Groq has daily token limits on the free tier.")
            print("\n   Solutions:")
            print("   1. Wait for the rate limit to reset (check error message for time)")
            print("   2. Switch to a different model in .env (GROQ_MODEL_ID)")
            print("   3. Upgrade to Groq's paid tier for higher limits")
            print("   4. Process smaller documents or reduce chunk size")
            print("\n   The system will automatically retry with exponential backoff.")
        elif "401" in error_msg or "authentication" in error_msg.lower():
            print("\n⚠️  Authentication Error!")
            print("   Check your GROQ_API_KEY in the .env file")
        elif "neo4j" in error_msg.lower() or "bolt://" in error_msg.lower():
            print("\n⚠️  Neo4j Connection Error!")
            print("   Make sure Neo4j is running and credentials are correct in .env")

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
                # Get total counts
                stats = session.run("MATCH (n) RETURN count(n) as nodes")
                total_nodes = stats.single()["nodes"]
                stats = session.run("MATCH ()-[r]->() RETURN count(r) as rels")
                total_rels = stats.single()["rels"]
                
                # Get entity types and counts (no limit - show all)
                # Use labels instead of n.type property for actual node types
                entity_result = session.run("""
                    CALL db.labels() YIELD label
                    WHERE label <> '__Entity'
                    CALL {
                        WITH label
                        MATCH (n)
                        WHERE label IN labels(n)
                        RETURN count(n) as count
                    }
                    RETURN label as type, count
                    ORDER BY count DESC
                """)
                entity_types = [(record["type"], record["count"]) for record in entity_result]
                
                # Get relationship types and counts (no limit - show all)
                rel_result = session.run("""
                    MATCH ()-[r]->()
                    RETURN type(r) as rel_type, count(*) as count
                    ORDER BY count DESC
                """)
                rel_types = [(record["rel_type"], record["count"]) for record in rel_result]
            
            # Show what's available
            if entity_types:
                print("📊 Database Overview:")
                print(f"\n  Total: {total_nodes} nodes, {total_rels} relationships")
                print(f"\nEntity Types ({len(entity_types)}):")
                for etype, count in entity_types:
                    print(f"  • {etype}: {count}")
                
                if rel_types:
                    print(f"\nRelationship Types ({len(rel_types)}):")
                    for rtype, count in rel_types:
                        print(f"  • {rtype}: {count}")
                
                # Generate smart example questions based on actual content
                print("\n💡 Example Questions:")
                print("  1. What are the main capabilities of GPT-4o?")
                print("  2. What failure modes does GPT-4o have?")
                print("  3. Which models does the research paper compare?")
                print("  4. What evaluation metrics were used in the study?")
                print("  5. What research directions are proposed?")
                print("  6. Show me all tasks that GPT-4o performs")
                print("  7. What datasets were used in the research?")
                print("  8. Which organizations are mentioned?")
                print("  9. What are the strengths identified in the paper?")
                print(" 10. How does GPT-4o handle different modalities?")
                print()
            else:
                print("⚠️  Database appears empty. Run the pipeline first (Option 1).\n")
                
        except Exception as e:
            print(f"Note: Could not fetch database overview ({e})\n")
        
        # llm = ChatGroq(
        #     model=os.getenv("GROQ_MODEL_ID", "llama-3.3-70b-versatile"),
        #     temperature=0
        # )
        from langchain_ollama import ChatOllama
    

        llm = ChatOllama(
            model="deepseek-v3.1:671b-cloud",      # or mistral, phi3, llama2, any model installed in Ollama
            temperature=0.2,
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
                # Invoke with LangSmith tracing if enabled
                config = {}
                if os.getenv("LANGCHAIN_TRACING_V2") == "true":
                    config["metadata"] = {"source": "interactive_chat"}
                
                result = chain.invoke({"query": question}, config=config)
                
                # Optional: Auto-evaluate response quality if LangSmith is enabled
                if os.getenv("LANGCHAIN_TRACING_V2") == "true" and result.get("result"):
                    try:
                        from langsmith import Client
                        client = Client()
                        if "__run" in result and result["__run"].get("id"):
                            # Simple auto-feedback on response length
                            response_text = result.get("result", "")
                            is_concise = len(response_text) < 2000
                            client.create_feedback(
                                run_id=result["__run"]["id"],
                                key="response_quality",
                                score=1.0 if is_concise else 0.7,
                                comment="Auto-eval: Response length check"
                            )
                    except Exception:
                        pass  # Evaluation is optional
                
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
