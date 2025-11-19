from neo4j import GraphDatabase
from typing import List, Dict, Any
import json
from .state import Entity, Relationship
from .guardrails import sanitize_label, sanitize_rel

CONSTRAINTS = [
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:__Entity) REQUIRE n.id IS UNIQUE"
]

def bootstrap_constraints(session):
    for c in CONSTRAINTS:
        session.run(c)

def flatten_properties(props: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """
    Flatten nested dictionaries and convert complex types to strings.
    Neo4j only accepts primitive types (str, int, float, bool) or arrays of primitives.
    """
    if not props:
        return {}
    
    flattened = {}
    for key, value in props.items():
        full_key = f"{prefix}{key}" if prefix else key
        
        if value is None:
            continue  # Skip None values
        elif isinstance(value, dict):
            # Flatten nested dicts with underscore separator
            nested = flatten_properties(value, f"{full_key}_")
            flattened.update(nested)
        elif isinstance(value, (list, tuple)):
            # Check if it's a list of primitives
            if all(isinstance(item, (str, int, float, bool)) for item in value):
                flattened[full_key] = list(value)
            else:
                # Convert complex lists to JSON string
                flattened[full_key] = json.dumps(value)
        elif isinstance(value, (str, int, float, bool)):
            # Primitive types are fine
            flattened[full_key] = value
        else:
            # Convert other types to string
            flattened[full_key] = str(value)
    
    return flattened

def write_to_neo4j(uri, user, pwd, entities: List[Entity], rels: List[Relationship], database=None):
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    with driver.session(database=database) as sess:
        bootstrap_constraints(sess)
        from collections import defaultdict
        by_type = defaultdict(list)
        for e in entities:
            # Flatten properties to ensure Neo4j compatibility
            flat_props = flatten_properties(e.properties or {})
            by_type[sanitize_label(e.type)].append({
                "id": e.id, 
                "name": e.name, 
                "type": e.type,  # Store the original type as a property
                "props": flat_props
            })
        q_nodes = """
        UNWIND $rows AS row
        MERGE (n:__Entity {id: row.id})
        SET n.name = coalesce(row.name, n.name), 
            n.type = row.type,
            n += row.props
        """
        for t, rows in by_type.items():
            sess.run(q_nodes, rows=rows)
            sess.run(f"UNWIND $ids AS id MATCH (n:__Entity {{id:id}}) SET n:`{t}`", ids=[r["id"] for r in rows])
        rel_by_type = defaultdict(list)
        for r in rels:
            # Flatten relationship properties too
            flat_rel_props = flatten_properties(r.properties or {})
            rel_by_type[sanitize_rel(r.type)].append({"source_id": r.source_id, "target_id": r.target_id, "props": flat_rel_props})
        q_rels_tpl = """
        UNWIND $rows AS row
        MATCH (s:__Entity {id: row.source_id})
        MATCH (t:__Entity {id: row.target_id})
        MERGE (s)-[r:%s]->(t)
        SET r += row.props
        """
        for rt, rows in rel_by_type.items():
            sess.run(q_rels_tpl % rt, rows=rows)
    driver.close()
