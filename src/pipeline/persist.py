from neo4j import GraphDatabase
from typing import List
from .state import Entity, Relationship
from .guardrails import sanitize_label, sanitize_rel

CONSTRAINTS = [
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:__Entity) REQUIRE n.id IS UNIQUE"
]

def bootstrap_constraints(session):
    for c in CONSTRAINTS:
        session.run(c)

def write_to_neo4j(uri, user, pwd, entities: List[Entity], rels: List[Relationship]):
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    with driver.session() as sess:
        bootstrap_constraints(sess)
        from collections import defaultdict
        by_type = defaultdict(list)
        for e in entities:
            by_type[sanitize_label(e.type)].append({"id": e.id, "name": e.name, "props": e.properties})
        q_nodes = """
        UNWIND $rows AS row
        MERGE (n:__Entity {id: row.id})
        SET n.name = coalesce(row.name, n.name), n += row.props
        """
        for t, rows in by_type.items():
            sess.run(q_nodes, rows=rows)
            sess.run(f"UNWIND $ids AS id MATCH (n:__Entity {{id:id}}) SET n:`{t}`", ids=[r["id"] for r in rows])
        rel_by_type = defaultdict(list)
        for r in rels:
            rel_by_type[sanitize_rel(r.type)].append({"source_id": r.source_id, "target_id": r.target_id, "props": r.properties})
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
