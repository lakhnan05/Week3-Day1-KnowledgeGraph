import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCS_FOLDER = Path("docs")

ENTITY_SCHEMA = {
    "title": "entities_output",
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "label": {"type": "string"},
                },
                "required": ["name", "label"],
            },
        }
    },
    "required": ["entities"],
}

RELATION_SCHEMA = {
    "title": "relationships_output",
    "type": "object",
    "properties": {
        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "relation": {"type": "string"},
                    "target": {"type": "string"},
                },
                "required": ["source", "relation", "target"],
            },
        }
    },
    "required": ["relationships"],
}


def make_llm():
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing in .env")
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        temperature=0,
        api_key=api_key,
    )


def make_graph():
    password = os.getenv("NEO4J_PASSWORD", "DBpassword05").strip()
    if not password:
        raise RuntimeError("NEO4J_PASSWORD is missing in .env")
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687").strip(),
        username=os.getenv("NEO4J_USERNAME", "neo4j").strip(),
        password=password,
        database=os.getenv("NEO4J_DATABASE", "neo4j").strip(),
    )


def load_docs():
    DOCS_FOLDER.mkdir(exist_ok=True)
    files = sorted(list(DOCS_FOLDER.glob("*.txt")) + list(DOCS_FOLDER.glob("*.md")))
    docs = [
        Document(page_content=f.read_text(encoding="utf-8").strip(), metadata={"source": f.name})
        for f in files
        if f.read_text(encoding="utf-8").strip()
    ]
    print(f"Loaded {len(docs)} doc(s)")
    return docs


def split_docs(docs, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunk(s)")
    return chunks


def extract_entities(chunks, llm):
    chain = (
        ChatPromptTemplate.from_template(
            "Extract key entities (Service, Tech, Team, Person, Concept) from:\n{text}"
        )
        | llm.with_structured_output(ENTITY_SCHEMA)
    )
    all_nodes = []
    for chunk in chunks:
        res = chain.invoke({"text": chunk.page_content})
        items = res.get("entities", [])
        seen = set()
        nodes = []
        for item in items:
            name = item.get("name", "").strip()
            label = item.get("label", "").strip() or "Entity"
            key = (name, label)
            if name and key not in seen:
                seen.add(key)
                nodes.append(Node(id=name, type=label))
        all_nodes.append(nodes)
    print(f"Extracted entities for {len(all_nodes)} chunk(s)")
    return all_nodes


def map_relationships(chunks, all_nodes, llm):
    chain = (
        ChatPromptTemplate.from_template(
            "Using ONLY these entities: {entities}\n"
            "Find relationships (USES, DEPENDS_ON, RUNS_ON, OWNED_BY, PARTNERED_WITH) in:\n{text}"
        )
        | llm.with_structured_output(RELATION_SCHEMA)
    )
    graph_docs = []
    for chunk, nodes in zip(chunks, all_nodes):
        lookup = {n.id: n for n in nodes}
        res = chain.invoke({
            "entities": [n.id for n in nodes],
            "text": chunk.page_content,
        })
        rels = []
        for r in res.get("relationships", []):
            src_id = r.get("source", "").strip()
            tgt_id = r.get("target", "").strip()
            rel_type = r.get("relation", "").strip().upper()
            if src_id in lookup and tgt_id in lookup and src_id != tgt_id and rel_type:
                rels.append(
                    Relationship(
                        source=lookup[src_id],
                        target=lookup[tgt_id],
                        type=rel_type,
                    )
                )
        graph_docs.append(GraphDocument(nodes=nodes, relationships=rels, source=chunk))
    print(f"Mapped relationships for {len(graph_docs)} chunk(s)")
    return graph_docs


def store_graph(graph_docs, graph):
    graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=True)
    graph.refresh_schema()
    print("Saved graph to Neo4j")


def query_graph(question, llm, graph):
    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        allow_dangerous_requests=True,
        return_intermediate_steps=True,
    )
    out = chain.invoke({"query": question})
    print("Answer:", out.get("result"))
    steps = out.get("intermediate_steps") or []
    if steps:
        print("Cypher:", steps[0].get("query"))


def prompt_for_question(default_question="What depends on Checkout API?"):
    user_q = input(f"Ask a graph question [{default_question}]: ").strip()
    return user_q or default_question


def run_qa_loop(llm, graph):
    while True:
        q = input("\nAsk a graph question (or type 'exit'): ").strip()
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        query_graph(q, llm, graph)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default=None)
    parser.add_argument("--loop", action="store_true", help="Keep asking questions until exit")
    parser.add_argument("--query-only", action="store_true", help="Skip ingestion and only query Neo4j")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    args = parser.parse_args()

    llm = make_llm()
    graph = make_graph()

    if not args.query_only:
        docs = load_docs()
        chunks = split_docs(docs, args.chunk_size, args.chunk_overlap)
        nodes = extract_entities(chunks, llm)
        graph_docs = map_relationships(chunks, nodes, llm)
        store_graph(graph_docs, graph)

    try:
        if args.loop:
            run_qa_loop(llm, graph)
        else:
            question = args.question or prompt_for_question()
            query_graph(question, llm, graph)
    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()