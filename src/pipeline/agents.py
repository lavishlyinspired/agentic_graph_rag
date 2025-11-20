import os, hashlib
import logging
from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from .state import *
from .guardrails import enforce_schema_allowlist, redact_pii
from .budget import Budget
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

def stable_id(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]

llm = ChatOllama(
    model="deepseek-v3.1:671b-cloud",      # or mistral, phi3, llama2, any model installed in Ollama
    temperature=0.2,
    format="json"  # Force JSON output for Ollama/deepseek
)
_budget = Budget()

def _account_usage(msg_like):
    md = getattr(msg_like, "usage_metadata", None)
    if md:
        _budget.account(md.get("input_tokens", 0), md.get("output_tokens", 0))

def get_budget_usage():
    """Get current budget usage statistics"""
    return _budget.usage

def _invoke_structured(pydantic_cls, messages):
    """Invoke LLM with structured output, with manual JSON parsing fallback.
    
    This function tries with_structured_output first, but if that fails,
    it gets the raw JSON response and parses it manually.
    """
    import json
    
    # Try structured output first
    try:
        resp = llm.with_structured_output(pydantic_cls).invoke(messages)
        _account_usage(resp)
        logger.debug(f"Successfully parsed {pydantic_cls.__name__} via with_structured_output")
        return resp
    except Exception as e:
        logger.warning(f"with_structured_output failed for {pydantic_cls.__name__}: {str(e)[:200]}")
    
    # Fallback: Get raw response and parse manually
    try:
        logger.info(f"Attempting manual JSON parse for {pydantic_cls.__name__}")
        raw_resp = llm.invoke(messages)
        _account_usage(raw_resp)
        
        # Clean the response - remove markdown code blocks if present
        content = raw_resp.content.strip()
        logger.debug(f"Raw response preview: {content[:500]}")
        
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        # Parse JSON and create Pydantic model
        data = json.loads(content)
        result = pydantic_cls(**data)
        logger.info(f"Successfully parsed {pydantic_cls.__name__} via manual fallback")
        return result
    except Exception as fallback_error:
        logger.error(f"All parsing methods failed for {pydantic_cls.__name__}")
        logger.error(f"Raw LLM response: {raw_resp.content[:1000]}")
        logger.error(f"Fallback error: {fallback_error}")
        raise fallback_error

_analyze_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert at analyzing documents and creating knowledge graph schemas. Based on the research focus and document preview, propose a comprehensive and flexible knowledge-graph schema. Define as many entity types and relationship types as needed to fully capture ALL the key concepts, actors, processes, organizations, locations, events, and connections in the domain. Do NOT limit yourself - extract everything relevant. Do NOT specify required_properties - leave them as empty lists to allow flexible extraction. Be creative, thorough, and comprehensive - think about what entities and relationships would be most valuable to extract from this specific document.\n\nIMPORTANT: Return ONLY valid JSON. Do not use markdown formatting, do not add explanatory text. Just pure JSON."),
    ("human", "Research focus: {focus}\n\nDocument preview (first 1000 characters):\n{preview}\n\nBased on this content, propose entity_types (with empty required_properties) and relationship_types (with empty required_properties) that will capture ALL important information in this document. Include a rationale. Be comprehensive - it's better to include more types than to miss important concepts.\n\nReturn your response as valid JSON only, no markdown.")
])

def analyze_schema(state: GraphState) -> GraphState:
    # Get document preview for context-aware schema generation
    preview = ""
    if state.get("docs") and len(state["docs"]) > 0:
        doc_text = state["docs"][0].get("text", "")
        preview = doc_text[:1000] if doc_text else ""
    
    resp = _invoke_structured(AnalysisOutput, _analyze_prompt.format_messages(
        focus=state["research_focus"],
        preview=preview
    ))
    ents = list(resp.entity_types or [])
    rels = list(resp.relationship_types or [])
    
    logger.info(f"LLM proposed {len(ents)} entity types: {[e.name for e in ents]}")
    logger.info(f"LLM proposed {len(rels)} relationship types: {[r.name for r in rels]}")
    
    for ue in state.get("user_entity_types", []): ents.append(EntityType(**ue))
    for ur in state.get("user_relationship_types", []): rels.append(RelationshipType(**ur))
    
    nts, rts = enforce_schema_allowlist([e.name for e in ents], [r.name for r in rels])
    
    logger.info(f"After allowlist filtering: {len(nts)} entity types kept: {nts}")
    logger.info(f"After allowlist filtering: {len(rts)} relationship types kept: {rts}")
    
    ents = [e for e in ents if e.name in nts]
    rels = [r for r in rels if r.name in rts]
    
    if len(ents) == 0:
        logger.warning("WARNING: No entity types remain after allowlist filtering! Check ALLOWED_NODE_TYPES in .env")
    if len(rels) == 0:
        logger.warning("WARNING: No relationship types remain after allowlist filtering! Check ALLOWED_REL_TYPES in .env")
    
    state["analyzed_schema"] = AnalysisOutput(entity_types=ents, relationship_types=rels, rationale=resp.rationale)
    return state

_extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert knowledge graph extraction system. Your task is to extract ALL entities and relationships from text based on the provided schema. Be extremely thorough and comprehensive:\n\n1. Extract EVERY entity that matches the entity types, including implicit mentions\n2. Capture ALL properties and attributes mentioned for each entity\n3. Identify ALL relationships between entities, even implied ones\n4. Use descriptive names for entities (not just generic terms)\n5. Add meaningful properties that provide context\n6. Include rationale explaining what you extracted\n\nIMPORTANT: Return valid JSON matching this EXACT structure:\n{{\n  \"entities\": [{{\"id\": \"unique_id\", \"type\": \"EntityType\", \"name\": \"Name\", \"properties\": {{}}, \"rationale\": \"...\"}}],\n  \"relationships\": [{{\"type\": \"RelType\", \"source_id\": \"entity_id_1\", \"target_id\": \"entity_id_2\", \"properties\": {{}}, \"rationale\": \"...\"}}],\n  \"chunk_index\": 0,\n  \"rationale\": \"...\"\n}}\n\nNote: Use 'source_id' and 'target_id' for relationships, not 'from_entity' or 'to_entity'."),
    ("human", "SCHEMA:\n\nEntity Types to Extract:\n{entity_types}\n\nRelationship Types to Extract:\n{relationship_types}\n\nTEXT TO ANALYZE (chunk #{chunk_index} from {doc_id}):\n\n```\n{chunk}\n```\n\nINSTRUCTIONS: Extract EVERY entity and relationship. Return JSON with 'entities', 'relationships', 'chunk_index' ({chunk_index}), and 'rationale'. For relationships, use 'source_id' and 'target_id' fields.")
])

def run_extractor_on_chunk(chunk: Dict[str, Any], schema: AnalysisOutput) -> ExtractionOutput:
    logger.info(f"Extracting from chunk {chunk['index']} (length: {len(chunk['text'])} chars)")
    logger.info(f"Chunk text preview: {chunk['text'][:200]}...")
    msg = _extract_prompt.format_messages(
        entity_types=[et.model_dump() for et in schema.entity_types],
        relationship_types=[rt.model_dump() for rt in schema.relationship_types],
        chunk_index=chunk["index"], doc_id=chunk["doc_id"], chunk=chunk["text"][:12000]
    )
    logger.info(f"Extraction prompt: {msg}")
    out = _invoke_structured(ExtractionOutput, msg)
    logger.info(f"LLM returned {len(out.entities)} entities and {len(out.relationships)} relationships for chunk {chunk['index']}")
    logger.info(f"Extraction output: entities={[e.model_dump() for e in out.entities]}, relationships={[r.model_dump() for r in out.relationships]}")
    ents = []
    for e in out.entities:
        if not e.id:
            e.id = stable_id(f"{e.type}|{e.name or ''}|{e.properties}")
        e.source_doc = chunk["doc_id"]; e.source_span = e.source_span or chunk["span"]
        e.properties = redact_pii(e.properties)
        ents.append(e)
    out.entities = ents
    logger.info(f"Final processed entities count: {len(ents)}")
    return out

_merge_prompt = ChatPromptTemplate.from_messages([
    ("system", """You merge near-duplicate entities of the same type into canonical records. Unify non-conflicting properties; prefer widely-used names.

CRITICAL: Return ONLY valid JSON. Use JSON array syntax [start, end] for source_span, NOT Python tuple syntax (start, end).

Example output format:
{{
  "canonical_entities": [
    {{
      "id": "ent_001",
      "type": "Technology",
      "name": "Artificial Intelligence",
      "source_span": [0, 1234],
      "properties": {{"domain": "Computer Science"}}
    }}
  ],
  "entity_id_map": {{
    "old_id_1": "ent_001",
    "old_id_2": "ent_001"
  }}
}}"""),
    ("human", "Entity type: {etype}\nCandidates: {candidates}\n\nIMPORTANT: Ensure source_span uses JSON array format [start, end] not tuple format (start, end).")])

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
    ("system", "You are a graph QA auditor. Remove reversed, vague, or semantically mismatched relationships. Do not remove nodes.\n\nReturn JSON matching this EXACT structure:\n{{\n  \"kept_relationships\": [{{\"type\": \"...\", \"source_id\": \"...\", \"target_id\": \"...\", \"properties\": {{}}, \"rationale\": \"...\"}}],\n  \"removed_relationships\": [{{\"type\": \"...\", \"source_id\": \"...\", \"target_id\": \"...\", \"properties\": {{}}, \"rationale\": \"...\"}}],\n  \"rationale\": \"...\"\n}}\n\nNote: Use 'kept_relationships' and 'removed_relationships' as field names, not 'kept' or 'removed'."),
    ("human", "Entity types: {entity_types}\n\nRelationship types: {relationship_types}\n\nRelationships to audit: {rels}\n\nReturn JSON with 'kept_relationships', 'removed_relationships', and 'rationale' fields.") ])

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
