from typing import List, Dict, Any, Optional, Tuple, TypedDict
from pydantic import BaseModel, Field, field_validator

class EntityType(BaseModel):
    name: str
    description: Optional[str] = None
    required_properties: List[str] = Field(default_factory=list)

class RelationshipType(BaseModel):
    name: str
    description: Optional[str] = None
    from_entity: Optional[str] = None
    to_entity: Optional[str] = None
    required_properties: List[str] = Field(default_factory=list)

class Entity(BaseModel):
    id: Optional[str] = None
    type: str
    name: Optional[str] = None
    properties: Dict[str, Any] = Field(default_factory=dict)
    source_doc: Optional[str] = None
    source_span: Optional[Tuple[int, int]] = None
    rationale: Optional[str] = None

class Relationship(BaseModel):
    type: str
    source_id: str
    target_id: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    confidence: Optional[float] = Field(default=None)
    rationale: Optional[str] = None
    
    @field_validator('confidence', mode='before')
    @classmethod
    def parse_confidence(cls, v):
        # Convert string "null" or empty string to None
        if isinstance(v, str) and (v.lower() == 'null' or v.strip() == ''):
            return None
        return v

class AnalysisOutput(BaseModel):
    entity_types: List[EntityType]
    relationship_types: List[RelationshipType]
    rationale: Optional[str] = None

class ExtractionOutput(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]
    chunk_index: int
    rationale: Optional[str] = None

class MergeOutput(BaseModel):
    canonical_entities: List[Entity]
    entity_id_map: Dict[str, str]
    rationale: Optional[str] = None

class OptimizeOutput(BaseModel):
    kept_relationships: List[Relationship]
    removed_relationships: List[Relationship]
    rationale: Optional[str] = None

class GraphState(TypedDict):
    research_focus: str
    user_entity_types: List[Dict[str, Any]]
    user_relationship_types: List[Dict[str, Any]]
    analyzed_schema: Optional[AnalysisOutput]
    docs: List[Dict[str, Any]]
    chunks: List[Dict[str, Any]]
    extractions: List[ExtractionOutput]
    merged: Optional[MergeOutput]
    optimized: Optional[OptimizeOutput]
    final_entities: List[Entity]
    final_relationships: List[Relationship]
    errors: List[str]
