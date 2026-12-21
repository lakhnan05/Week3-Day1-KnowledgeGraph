# Knowledge Graph Pipeline

This repository demonstrates two ways to build a knowledge graph from text documents:

- [`kg_pipeline.py`](kg_pipeline.py) provides a staged OpenAI + Neo4j pipeline with JSON artifacts.
- [`kg_pipeline_lang.py`](kg_pipeline_lang.py) provides a LangChain/LangChain-Neo4j pipeline that chunks documents and stores graph documents directly.

Both pipelines can load `.txt` and `.md` files from [`docs/`](docs), extract entities and relationships with OpenAI, store the graph in Neo4j, and answer questions about the stored graph.

## Prerequisites

- Python 3.10 or newer
- An OpenAI API key
- A running Neo4j instance (Neo4j Desktop/local Neo4j or AuraDB)

## Setup

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o-mini

NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j
```

For Neo4j AuraDB, set `NEO4J_URI` to the Aura connection URI (usually `neo4j+s://...`). Keep `.env` private and never commit API keys or passwords.

## Documents

Place source documents in [`docs/`](docs). The included [`docs/sampleTxt.txt`](docs/sampleTxt.txt) is used as the default sample.

Supported extensions:

- `.txt`
- `.md`

## Staged pipeline

Run the complete staged pipeline:

```powershell
python kg_pipeline.py
```

The default run loads documents, extracts entities, maps relationships, stores the graph in Neo4j, and searches for the default question (`Redis`).

Run individual steps:

```powershell
python kg_pipeline.py --step load
python kg_pipeline.py --step extract
python kg_pipeline.py --step map
python kg_pipeline.py --step store
python kg_pipeline.py --step query --question "Checkout API"
```

The `extract` and `map` steps write intermediate JSON files to [`artifacts/entities.json`](artifacts/entities.json) and [`artifacts/triples.json`](artifacts/triples.json). The `store` step reads those files.

## LangChain pipeline

Ingest documents and answer a question:

```powershell
python kg_pipeline_lang.py --question "What depends on Checkout API?"
```

Run with custom document chunk settings:

```powershell
python kg_pipeline_lang.py --chunk-size 800 --chunk-overlap 100
```

Start an interactive question loop:

```powershell
python kg_pipeline_lang.py --loop
```

Query an existing Neo4j graph without ingestion:

```powershell
python kg_pipeline_lang.py --query-only --question "What depends on Checkout API?"
```

If `--question` is omitted in non-loop mode, the script prompts for a question.

## Neo4j

The staged pipeline creates `Entity` nodes and `RELATES` relationships. LangChain-Neo4j uses `GraphDocument` ingestion and may add document/source metadata based on the integration's configuration.

Useful Neo4j Browser queries:

```cypher
MATCH (n) RETURN n LIMIT 100;
```

```cypher
MATCH (a)-[r]->(b)
RETURN a, r, b
LIMIT 100;
```

To inspect the staged pipeline's generated entities and relationships:

```cypher
MATCH (a:Entity)-[r:RELATES]->(b:Entity)
RETURN a.name AS source, r.type AS relation, b.name AS target
LIMIT 100;
```

## Project structure

```text
.
|-- README.md
|-- kg_pipeline.py          # Staged OpenAI + Neo4j pipeline
|-- kg_pipeline_lang.py     # LangChain/LangChain-Neo4j pipeline
|-- requirements.txt
|-- docs/                   # Source .txt and .md documents
|-- artifacts/              # Generated entities.json and triples.json
`-- gitignore               # Repository ignore entries
```

## Notes

- A final full run of `kg_pipeline.py` can make more than one OpenAI API call.
- Relationship extraction quality depends on the source text and selected model.
- Neo4j must be running and reachable before the `store`, `query`, or LangChain graph operations are run.
- Keep Neo4j credentials and OpenAI credentials out of source control.
