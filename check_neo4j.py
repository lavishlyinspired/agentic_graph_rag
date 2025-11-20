"""Quick script to check Neo4j database contents"""
import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
user = os.getenv("NEO4J_USER", "neo4j")
password = os.getenv("NEO4J_PASSWORD", "password")
database = os.getenv("NEO4J_DATABASE", "neo4j")

driver = GraphDatabase.driver(uri, auth=(user, password))

with driver.session(database=database) as session:
    # Count nodes
    result = session.run("MATCH (n) RETURN count(n) as count")
    node_count = result.single()["count"]
    
    # Count relationships
    result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
    rel_count = result.single()["count"]
    
    # Get node labels
    result = session.run("CALL db.labels()")
    labels = [record["label"] for record in result]
    
    # Get relationship types
    result = session.run("CALL db.relationshipTypes()")
    rel_types = [record["relationshipType"] for record in result]
    
    print(f"\n{'='*60}")
    print(f"Neo4j Database: {database}")
    print(f"{'='*60}")
    print(f"\n📊 Statistics:")
    print(f"  • Total Nodes: {node_count}")
    print(f"  • Total Relationships: {rel_count}")
    print(f"\n🏷️  Node Labels ({len(labels)}):")
    for label in sorted(labels):
        result = session.run(f"MATCH (n:{label}) RETURN count(n) as count")
        count = result.single()["count"]
        print(f"  • {label}: {count}")
    
    print(f"\n🔗 Relationship Types ({len(rel_types)}):")
    for rel_type in sorted(rel_types):
        result = session.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) as count")
        count = result.single()["count"]
        print(f"  • {rel_type}: {count}")
    
    print(f"\n{'='*60}\n")

driver.close()
