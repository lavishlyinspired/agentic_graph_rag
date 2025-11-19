import os, hashlib
from typing import List, Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from langchain_cerebras import ChatCerebras
from langchain_core.prompts import ChatPromptTemplate
from .state import *
from .guardrails import enforce_schema_allowlist, redact_pii
from .budget import Budget

def stable_id(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]

MODEL_ID = os.getenv("CEREBRAS_MODEL_ID", "llama-3.3-70b")
llm = ChatCerebras(model=MODEL_ID, temperature=0)
_budget = Budget()

def _account_usage(msg_like):
    md = getattr(msg_like, "usage_metadata", None)
    if md:
        _budget.account(md.get("input_tokens", 0), md.get("output_tokens", 0))

@retry(reraise=True, stop=stop_after_attempt(3), wait=wait_exponential(1, 8), retry=retry_if_exception_type(Exception))
def _invoke_structured(pydantic_cls, messages):
    resp = llm.with_structured_output(pydantic_cls).invoke(messages)
    _account_usage(resp)
    return resp

_analyze_prompt = ChatPromptTemplate.from_messages([
    ("system", "You propose a concise knowledge-graph schema for the user's research focus."),
    ("human", "Research focus:{focus} Return JSON with entity_types, relationship_types, rationale.")
])

def analyze_schema(state: GraphState) -> GraphState:
    resp = _invoke_structured(AnalysisOutput, _analyze_prompt.format_messages(focus=state["research_focus"]))
    ents = list(resp.entity_types or [])
    rels = list(resp.relationship_types or [])
    for ue in state.get("user_entity_types", []): ents.append(EntityType(**ue))
    for ur in state.get("user_relationship_types", []): rels.append(RelationshipType(**ur))
    nts, rts = enforce_schema_allowlist([e.name for e in ents], [r.name for r in rels])
    ents = [e for e in ents if e.name in nts]
    rels = [r for r in rels if r.name in rts]
    state["analyzed_schema"] = AnalysisOutput(entity_types=ents, relationship_types=rels, rationale=resp.rationale)
    return state

_extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract entities and relationships from the chunk using the provided schema. Return JSON exactly matching the schema. Include rationale."),
    ("human", "Entity types: {entity_types} Relationship types: {relationship_types} Chunk #{chunk_index} from {doc_id}: ``` {chunk}```")
])

def run_extractor_on_chunk(chunk: Dict[str, Any], schema: AnalysisOutput) -> ExtractionOutput:
    msg = _extract_prompt.format_messages(
        entity_types=[et.model_dump() for et in schema.entity_types],
        relationship_types=[rt.model_dump() for rt in schema.relationship_types],
        chunk_index=chunk["index"], doc_id=chunk["doc_id"], chunk=chunk["text"][:12000]
    )
    out = _invoke_structured(ExtractionOutput, msg)
    ents = []
    for e in out.entities:
        if not e.id:
            e.id = stable_id(f"{e.type}|{e.name or ''}|{e.properties}")
        e.source_doc = chunk["doc_id"]; e.source_span = e.source_span or chunk["span"]
        e.properties = redact_pii(e.properties)
        ents.append(e)
    out.entities = ents
    return out

_merge_prompt = ChatPromptTemplate.from_messages([
    ("system", "You merge near-duplicate entities of the same type into canonical records. Unify non-conflicting properties; prefer widely-used names. Return canonical_entities and entity_id_map."),
    ("human", "Entity type: {etype} Candidates: {candidates}")])

def merge_entities(state: GraphState) -> GraphState:
    from collections import defaultdict
    groups = defaultdict(list)
    for ex in state["extractions"]:
        for e in ex.entities:
            groups[e.type].append(e)

    canon: List[Entity] = []
    id_map: Dict[str, str] = {}
    for etype, ents in groups.items():
        msg = _merge_prompt.format_messages(etype=etype, candidates=[e.model_dump() for e in ents])
        merged = _invoke_structured(MergeOutput, msg)
        for e in merged.canonical_entities:
            e.properties = redact_pii(e.properties)
        canon.extend(merged.canonical_entities)
        id_map.update(merged.entity_id_map)

    state["merged"] = MergeOutput(
        canonical_entities=canon, entity_id_map=id_map,
        rationale="LLM canonicalization with safety"
    )
    return state

_opt_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a graph QA auditor. Remove reversed, vague, or semantically mismatched relationships. Do not remove nodes. Return kept and removed lists with rationale."),
    ("human", "Entity types: {entity_types} Relationship types: {relationship_types} Relationships: {rels}") ])

def remap_relationships(extractions: List[ExtractionOutput], id_map: Dict[str, str]) -> List[Relationship]:
    remapped = []
    for ex in extractions:
        for r in ex.relationships:
            r.source_id = id_map.get(r.source_id, r.source_id)
            r.target_id = id_map.get(r.target_id, r.target_id)
            remapped.append(r)
    return remapped

def optimize_graph(state: GraphState) -> GraphState:
    schema = state["analyzed_schema"]
    id_map = (state["merged"] or MergeOutput(canonical_entities=[], entity_id_map={})).entity_id_map
    all_rels = remap_relationships(state["extractions"], id_map)
    msg = _opt_prompt.format_messages(
        entity_types=[et.model_dump() for et in schema.entity_types],
        relationship_types=[rt.model_dump() for rt in schema.relationship_types],
        rels=[r.model_dump() for r in all_rels]
    )
    out = _invoke_structured(OptimizeOutput, msg)
    state["final_entities"] = state["merged"].canonical_entities if state["merged"] else []
    state["final_relationships"] = out.kept_relationships
    state["optimized"] = out
    return state
