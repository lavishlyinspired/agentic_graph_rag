"""Test merge operation to see actual error"""
import logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

from src.pipeline.state import Entity, MergeOutput
from src.pipeline.agents import _merge_prompt, llm
import json

# Create some test entities
test_entities = [
    Entity(
        id="e1",
        type="Model",
        name="GPT-4o",
        properties={"version": "4o"},
        source_span=(0, 100)
    ),
    Entity(
        id="e2",
        type="Model",
        name="GPT4o",
        properties={"version": "4.0"},
        source_span=(200, 300)
    )
]

# Format the merge prompt
msg = _merge_prompt.format_messages(
    etype="Model",
    candidates=[e.model_dump() for e in test_entities]
)

print("\n=== Testing Merge Operation ===\n")
print(f"Prompt: {msg[1].content[:500]}")

# Try with_structured_output
print("\n--- Attempting with_structured_output ---")
try:
    result = llm.with_structured_output(MergeOutput).invoke(msg)
    print(f"✓ SUCCESS via with_structured_output")
    print(f"Canonical entities: {len(result.canonical_entities)}")
except Exception as e:
    print(f"✗ FAILED: {type(e).__name__}: {str(e)[:500]}")
    
    # Try manual parsing
    print("\n--- Attempting manual JSON parsing ---")
    try:
        raw_resp = llm.invoke(msg)
        content = raw_resp.content.strip()
        
        print(f"Raw response length: {len(content)} chars")
        print(f"Raw response preview:\n{content[:800]}\n")
        
        # Clean markdown
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        # Parse JSON
        data = json.loads(content)
        print(f"✓ JSON parsed successfully")
        print(f"Keys in response: {list(data.keys())}")
        
        # Create Pydantic model
        result = MergeOutput(**data)
        print(f"✓ Pydantic model created successfully")
        print(f"Canonical entities: {len(result.canonical_entities)}")
        print(f"Entity ID map: {len(result.entity_id_map)} mappings")
        
    except Exception as e2:
        print(f"✗ Manual parsing also failed: {type(e2).__name__}: {str(e2)[:500]}")
        import traceback
        traceback.print_exc()
