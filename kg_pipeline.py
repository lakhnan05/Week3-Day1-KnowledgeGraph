import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parent
DOCS_DIR = ROOT_DIR / "docs"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ENTITIES_PATH = ARTIFACTS_DIR / "entities.json"
TRIPLES_PATH = ARTIFACTS_DIR / "triples.json"

load_dotenv(ROOT_DIR / ".env")


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing in .env")
    return OpenAI(api_key=api_key)


def get_neo4j_driver():
    uri = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687").strip()
    user = os.getenv("NEO4J_USERNAME", "neo4j").strip()
    password = os.getenv("NEO4J_PASSWORD", "DBpassword05").strip()
    if not password:
        raise RuntimeError("NEO4J_PASSWORD is missing in .env")
    return GraphDatabase.driver(uri, auth=(user, password))


# 1. Document Loader
def step_load_docs() -> list[dict]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.md")))
    docs = []
    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"source": path.name, "text": text})
    print(f"[load] Loaded {len(docs)} document(s)")
    return docs


# 2. Entity Extraction
def step_extract_entities(docs: list[dict]) -> list[dict]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    client = get_openai_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    extracted = []
    for doc in docs:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract key entities from the text. Return JSON with key "
                        "'entities': list of {'name': str, 'type': 'Service'|'Tech'|'Concept'|'Team'}."
                    ),
                },
                {"role": "user", "content": doc["text"]},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        for ent in data.get("entities", []):
            extracted.append({
                "source": doc["source"],
                "name": ent.get("name", "").strip(),
                "type": ent.get("type", "Concept").strip(),
            })

    ENTITIES_PATH.write_text(json.dumps(extracted, indent=2), encoding="utf-8")
    print(f"[extract] Saved {len(extracted)} entity record(s) -> {ENTITIES_PATH}")
    return extracted


# 3. Relationship Mapping
def step_map_relationships(docs: list[dict], entities: list[dict]) -> list[dict]:
    client = get_openai_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    entity_names = sorted({e["name"] for e in entities if e["name"]})

    triples = []
    for doc in docs:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Map relationships between the provided entities based on the text. "
                        "Return JSON with key 'triples': list of "
                        "{'source': str, 'relation': 'USES'|'DEPENDS_ON'|'OWNED_BY'|'RELATED_TO', 'target': str}."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Entities: {entity_names}\n\nText:\n{doc['text']}",
                },
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        for t in data.get("triples", []):
            if t.get("source") and t.get("relation") and t.get("target"):
                triples.append({
                    "source": t["source"].strip(),
                    "relation": t["relation"].strip().upper().replace(" ", "_"),
                    "target": t["target"].strip(),
                })

    TRIPLES_PATH.write_text(json.dumps(triples, indent=2), encoding="utf-8")
    print(f"[map] Saved {len(triples)} relationship(s) -> {TRIPLES_PATH}")
    return triples


# 4. Graph Storage (Neo4j Desktop now; AuraDB later via .env)
def step_store_graph(entities: list[dict], triples: list[dict]) -> None:
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip()
    driver = get_neo4j_driver()
    try:
        with driver.session(database=database) as session:
            session.run(
                "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS "
                "FOR (e:Entity) REQUIRE e.name IS UNIQUE"
            )
            for ent in entities:
                if not ent["name"]:
                    continue
                session.run(
                    "MERGE (e:Entity {name: $name}) "
                    "SET e.type = $type, e.source = $source",
                    name=ent["name"],
                    type=ent["type"],
                    source=ent["source"],
                )
            for t in triples:
                session.run(
                    "MATCH (a:Entity {name: $src}), (b:Entity {name: $dst}) "
                    "MERGE (a)-[r:RELATES {type: $rel}]->(b)",
                    src=t["source"],
                    dst=t["target"],
                    rel=t["relation"],
                )
    finally:
        driver.close()
    print(f"[store] Upserted {len(entities)} entities and {len(triples)} relationships into Neo4j")


# 5. Graph Query
def step_query_graph(question: str) -> None:
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip()
    driver = get_neo4j_driver()
    try:
        with driver.session(database=database) as session:
            records = session.run(
                "MATCH (a:Entity)-[r:RELATES]->(b:Entity) "
                "WHERE toLower(a.name) CONTAINS toLower($q) "
                "   OR toLower(b.name) CONTAINS toLower($q) "
                "   OR toLower(r.type) CONTAINS toLower($q) "
                "RETURN a.name AS source, r.type AS relation, b.name AS target "
                "LIMIT 25",
                q=question,
            )
            rows = [dict(rec) for rec in records]
    finally:
        driver.close()

    print(f"[query] Matches for '{question}': {len(rows)}")
    for row in rows:
        print(f"  ({row['source']}) -[:{row['relation']}]-> ({row['target']})")


def main():
    parser = argparse.ArgumentParser(description="Single-file Knowledge Graph pipeline")
    parser.add_argument(
        "--step",
        choices=["load", "extract", "map", "store", "query", "all"],
        default="all",
    )
    parser.add_argument("--question", default="Redis")
    args = parser.parse_args()

    if args.step == "load":
        step_load_docs()
    elif args.step == "extract":
        docs = step_load_docs()
        step_extract_entities(docs)
    elif args.step == "map":
        docs = step_load_docs()
        entities = json.loads(ENTITIES_PATH.read_text(encoding="utf-8"))
        step_map_relationships(docs, entities)
    elif args.step == "store":
        entities = json.loads(ENTITIES_PATH.read_text(encoding="utf-8"))
        triples = json.loads(TRIPLES_PATH.read_text(encoding="utf-8"))
        step_store_graph(entities, triples)
    elif args.step == "query":
        step_query_graph(args.question)
    else:
        docs = step_load_docs()
        entities = step_extract_entities(docs)
        triples = step_map_relationships(docs, entities)
        step_store_graph(entities, triples)
        step_query_graph(args.question)


if __name__ == "__main__":
    main()