# Quick Start Guide - Generic Knowledge Graph Extraction

This system automatically extracts entities and relationships from **any PDF or text document** and builds a queryable knowledge graph.

## 🚀 Getting Started (3 Steps)

### Step 1: Prepare Your Document
- Place any PDF or text file in the `data/` directory
- Or have the full path ready to your document

### Step 2: Run the Pipeline
```bash
python main.py
```
- Select **Option 1: Run Pipeline**
- Enter your document path (or press Enter for default)
- Review the document preview
- Enter research focus or press Enter to auto-detect
- Wait for extraction to complete

### Step 3: Query Your Knowledge Graph
- Select **Option 2: Chat with Knowledge Graph**
- Ask questions in natural language
- Type `help` for example questions
- Type `back` to return to menu

## 📄 Example Documents Included

Try these sample documents to see how the system works:

1. **`data/sample.pdf`** - Image editing dataset documentation
2. **`data/business_case_study.txt`** - Corporate digital transformation project
3. **`data/medical_research.txt`** - Clinical trial research study

Each document is from a completely different domain to demonstrate the system's versatility!

## 💡 Tips for Best Results

### Document Quality
- ✅ **Use text-based PDFs** (not scanned images)
- ✅ **Optimal length**: 1-50 pages
- ✅ **Clear structure**: Headings and sections help
- ✅ **Rich content**: More detailed documents = better graphs

### Research Focus
You can either:
- **Specify focus**: "Business processes and stakeholders"
- **Auto-detect**: Just press Enter for generic extraction

Good research focus examples:
- Research papers: `"Research methodologies and findings"`
- Business docs: `"Business processes, stakeholders, and outcomes"`
- Technical docs: `"System architecture, components, and integrations"`
- Medical: `"Clinical procedures, medications, and outcomes"`
- General: `"Key concepts and relationships"` (works for anything!)

## 🤔 Example Questions to Ask

Once your document is processed, try questions like:

### General Questions
- "What entities are in the knowledge graph?"
- "Show me all the connections"
- "What are the main concepts?"

### Specific Queries
- "What are all the [entity type]s?" 
- "How is [entity A] related to [entity B]?"
- "What properties does [entity name] have?"
- "List all relationships of type [relationship]"

### Analytical Questions
- "What is the most connected entity?"
- "How many [entity type] are there?"
- "Show me the relationships between [concept A] and [concept B]"

## 🎯 Use Cases

This system works great for:

📚 **Research & Academia**
- Literature reviews and paper analysis
- Understanding research methodologies
- Mapping scientific concepts

💼 **Business & Strategy**  
- Business process documentation
- Stakeholder mapping
- Project analysis

🔧 **Technical Documentation**
- System architecture understanding
- API documentation analysis
- Technical specification mapping

🏥 **Medical & Healthcare**
- Clinical trial analysis
- Treatment protocol mapping
- Medical procedure documentation

📖 **General Knowledge**
- Any structured document
- Educational materials
- Reports and case studies

## 🛠 Troubleshooting

### "Very few entities extracted"
- Check that research focus matches document content
- Try auto-detect mode (press Enter without typing)
- Verify PDF has readable text (not scanned image)
- Use a more detailed document

### "Database appears empty"
- Make sure you ran Option 1 (pipeline) first
- Check that Neo4j is running
- Verify .env configuration

### "Error connecting to Neo4j"
- Start Neo4j database
- Check NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env
- Verify database name is correct

## 📊 Advanced Options

### Option 3: Direct Cypher Queries
For advanced users familiar with graph query language:
```cypher
MATCH (n) RETURN count(n)  // Count all nodes
MATCH ()-[r]->() RETURN type(r), count(r)  // Count relationships by type
MATCH (n:EntityType) RETURN n LIMIT 10  // Get 10 entities of specific type
```

### Option 4: View Database Stats
Quick overview of what's in your knowledge graph:
- Total nodes and relationships
- Entity type distribution
- Relationship type distribution

## 🎓 Understanding the Pipeline

What happens behind the scenes:

1. **Document Loading** - Reads your PDF/text file
2. **Schema Generation** - AI analyzes content and creates appropriate entity/relationship types
3. **Chunking** - Splits document into manageable pieces
4. **Extraction** - AI extracts entities and relationships from each chunk
5. **Merging** - Combines duplicate entities
6. **Optimization** - Cleans up invalid relationships
7. **Storage** - Writes to Neo4j graph database

## 📧 Need Help?

- Check logs for detailed error messages
- Review document preview to ensure content loaded correctly
- Try different research focus descriptions
- Use the included sample documents to verify system is working

---

**Ready to start? Run `python main.py` and select Option 1!** 🚀
