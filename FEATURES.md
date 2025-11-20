# Features Status - Agentic Graph RAG

This document explains all the features and how they're being used in the system.

## ✅ Active Features

### 1. Advanced Chunking with Chonkie (`src/loaders/pdf_loader.py`)
**Status: ACTIVE**

Uses Chonkie for token-aware, semantically coherent document chunking with automatic fallback.

- **Library**: Chonkie v1.4.2+
- **Advantages over basic splitters**:
  - Token-aware chunking (respects token boundaries)
  - Better semantic coherence
  - More accurate for LLM processing
  - Multiple strategies available (Token, Semantic, SDPM)
- **Fallback**: RecursiveCharacterTextSplitter if Chonkie unavailable
- **Configuration**: Uses same `chunk_size` and `chunk_overlap` parameters

**How to see it:**
Run the pipeline and look for "📄 Document Processing" with "Chunking method: chonkie"

### 2. Budget Management (`src/pipeline/budget.py`)
**Status: ACTIVE**

The budget system tracks and limits LLM token usage to prevent runaway costs.

- **Location**: Imported and used in `src/pipeline/agents.py`
- **Configuration**: `.env` file
  ```
  MAX_INPUT_TOKENS=600000
  MAX_OUTPUT_TOKENS=120000
  MAX_TOTAL_TOKENS=700000
  ```
- **Usage**: 
  - Every LLM call is tracked via `_account_usage()` function
  - Budget usage is reported after pipeline completion
  - Raises `RuntimeError` if limits are exceeded

**How to see it:**
Run the pipeline and look for "📊 Token Usage" in the output.

### 2. Guardrails (`src/pipeline/guardrails.py`)
**Status: ACTIVE**

Multiple security and quality guardrails are enforced:

#### a) PII Redaction
- **Function**: `redact_pii()`
- **What it does**: Removes sensitive information (emails, phone numbers, IDs)
- **Applied**: Every entity's properties before storage (line 98 in agents.py)
- **Patterns detected**:
  - 12-digit numbers (credit cards, etc.)
  - Email addresses
  - Phone numbers (10 digits)
  - Specific ID patterns

#### b) Schema Allowlist
- **Function**: `enforce_schema_allowlist()`
- **What it does**: Filters entity/relationship types against allowed lists
- **Configuration**: `.env` file
  ```
  ALLOWED_NODE_TYPES=  # Empty = allow all
  ALLOWED_REL_TYPES=   # Empty = allow all
  ```
- **Applied**: During schema analysis (line 60 in agents.py)
- **Logging**: Warns if no types remain after filtering

#### c) Cypher Query Validation
- **Function**: `validate_cypher_readonly()`
- **What it does**: Blocks write operations in chat queries
- **Prevents**: MERGE, CREATE, DELETE, SET, REMOVE, LOAD CSV
- **Note**: Currently available but not fully integrated into chat

**How to see it:**
Check the "🛡️ Security & Guardrails" section in pipeline output.

### 3. LangSmith Evaluation (`src/evals/online_chat_eval.py`)
**Status: ACTIVE (when LANGCHAIN_TRACING_V2=true)**

Automatic evaluation and feedback for chat interactions.

- **Configuration**: `.env` file
  ```
  LANGCHAIN_TRACING_V2=true
  LANGSMITH_API_KEY=your_key
  LANGCHAIN_PROJECT=agentic-graph-rag
  ```
- **What it tracks**:
  - All LLM calls with full context
  - Generated Cypher queries
  - Response quality metrics
  - Token usage per call
- **Auto-feedback**: Response length evaluation (<2000 chars = good)

**How to use it:**
1. Set `LANGCHAIN_TRACING_V2=true` in `.env`
2. Run pipeline or chat
3. View traces at https://smith.langchain.com

### 4. Retry Logic with Exponential Backoff
**Status: ACTIVE**

All LLM calls are wrapped with retry logic:
- **Implementation**: `@retry` decorator in agents.py
- **Max attempts**: 3
- **Backoff**: Exponential (1s, 2s, 4s, 8s)
- **Handles**: All exceptions from LLM calls

### 5. Concurrent Processing
**Status: ACTIVE**

Extraction runs in parallel for multiple chunks:
- **Implementation**: `ThreadPoolExecutor` in graph_orchestrator.py
- **Configuration**: `CONCURRENCY=6` in `.env`
- **Benefit**: Faster processing for large documents

### 6. Property Flattening for Neo4j
**Status: ACTIVE**

Nested dictionaries are flattened before storage:
- **Location**: `src/pipeline/persist.py`
- **Function**: `flatten_properties()`
- **Handles**: Nested dicts, arrays, complex types
- **Converts**: `{"nested": {"key": "value"}}` → `{"nested_key": "value"}`

## 📊 Feature Summary Matrix

| Feature | Status | Config Required | Auto-Active | User-Visible |
|---------|--------|----------------|-------------|--------------|
| Chonkie Chunking | ✅ Active | None (auto-detect) | Yes | Yes (chunker type) |
| Budget Management | ✅ Active | `.env` limits | Yes | Yes (in output) |
| PII Redaction | ✅ Active | None | Yes | Silent |
| Schema Allowlist | ✅ Active | `.env` lists | Yes | Yes (if used) |
| LangSmith Tracing | ✅ Active | API key + flag | No | Via web UI |
| Auto-Evaluation | ✅ Active | Tracing enabled | No | Via LangSmith |
| Retry Logic w/ Backoff | ✅ Active | None | Yes | Silent (5 attempts) |
| Concurrent Processing | ✅ Active | `.env` workers | Yes | Silent |
| Property Flattening | ✅ Active | None | Yes | Silent |

## 🔧 Configuration Recommendations

### For Development
```env
# Allow all entity types
ALLOWED_NODE_TYPES=
ALLOWED_REL_TYPES=

# Generous limits
MAX_TOTAL_TOKENS=1000000

# Enable tracing
LANGCHAIN_TRACING_V2=true

# More parallelism
CONCURRENCY=10
```

### For Production
```env
# Restrict to known types
ALLOWED_NODE_TYPES=Person,Organization,Location,Event
ALLOWED_REL_TYPES=WORKS_AT,LOCATED_IN,PARTICIPATES_IN

# Conservative limits
MAX_TOTAL_TOKENS=500000

# Enable tracing
LANGCHAIN_TRACING_V2=true

# Balanced parallelism
CONCURRENCY=6
```

## 📝 Adding New Guardrails

To add a custom guardrail:

1. Add function to `src/pipeline/guardrails.py`
2. Import in `src/pipeline/agents.py`
3. Call at appropriate point in pipeline
4. Add configuration to `.env` if needed
5. Update this document

## 🔍 Verifying Features Are Active

### Check Budget Usage
```bash
# Run pipeline and look for:
# 📊 Token Usage:
#   • Input tokens: 12,345
#   • Output tokens: 3,456
#   • Total tokens: 15,801
```

### Check Guardrails Status
```bash
# After pipeline runs, look for:
# 🛡️ Security & Guardrails:
#   • PII redaction: Active
#   • Schema allowlist: Active/Disabled
#   • Token budget limit: 700,000 tokens
```

### Check LangSmith Integration
```bash
# During pipeline run, look for console output with:
# "LangSmith tracing enabled"
# Or visit: https://smith.langchain.com
```

## 🎯 Future Enhancements

Potential additions:
- [ ] Content moderation guardrail
- [ ] Response quality scoring model
- [ ] A/B testing for different prompts
- [ ] Custom evaluation metrics
- [ ] Rate limiting per user
- [ ] Data classification guardrail
- [ ] Output validation against schema

---

**Last Updated**: November 20, 2025
