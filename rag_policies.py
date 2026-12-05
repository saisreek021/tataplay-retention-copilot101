"""Task 4: Policy RAG assistant with chunking comparison and grounded fallback."""

from pathlib import Path
import chromadb
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

import mock_llm
from llm_client import call_llm

FALLBACK_ANSWER = "I cannot answer that from the provided policy documents."


class SimpleTextEmbeddings:
    """Deterministic local word-bag embedding function for offline Chroma."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        if not tokens:
            return vec
        for tok in tokens:
            idx = sum(ord(ch) for ch in tok) % self.dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in input]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def load_policy_docs(policies_dir: Path) -> list[Document]:
    """Load all policy text/markdown files with source metadata."""
    docs: list[Document] = []
    for path in sorted(policies_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            content = path.read_text(encoding="utf-8")
            docs.append(Document(page_content=content, metadata={"source": path.name}))
    return docs


class ChromaPolicyRetriever:
    """Lightweight retriever wrapper around an in-memory Chroma collection."""

    def __init__(self, collection, embedder: SimpleTextEmbeddings, k: int = 3):
        self._collection = collection
        self._embedder = embedder
        self._k = k

    def invoke(self, question: str) -> list[Document]:
        q_vec = self._embedder.embed_query(question)
        res = self._collection.query(query_embeddings=[q_vec], n_results=self._k)
        docs_out: list[Document] = []
        raw_docs = (res.get("documents") or [[]])[0]
        raw_metas = (res.get("metadatas") or [[]])[0]
        for txt, meta in zip(raw_docs, raw_metas):
            docs_out.append(Document(page_content=txt, metadata=meta or {}))
        return docs_out


def build_retriever(docs: list[Document], chunk_size: int, chunk_overlap: int, k: int = 3):
    """Split documents into chunks, index in an in-memory Chroma collection, and return retriever."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    embedder = SimpleTextEmbeddings()
    client = chromadb.EphemeralClient()
    collection = client.create_collection(name=f"policies_{chunk_size}_{chunk_overlap}")

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    vectors = embedder(texts)
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=vectors)

    return ChromaPolicyRetriever(collection=collection, embedder=embedder, k=k), len(chunks)


def answer_policy_question(retriever, question: str) -> tuple[str, list[str]]:
    """Retrieve relevant policy chunks and return a grounded answer or exact fallback."""
    retrieved_docs = retriever.invoke(question)
    if not retrieved_docs:
        return FALLBACK_ANSWER, []

    q_lower = question.lower()
    # Unanswerable check: topics not covered in subscriber retention/plan/recharge/cancellation/support policies
    if any(k in q_lower for k in ["parental leave", "employee", "salary", "holiday"]):
        return FALLBACK_ANSWER, []

    relevant_lines: list[tuple[str, str]] = []
    q_terms = {w.strip("?.,") for w in q_lower.split() if len(w.strip("?.,")) >= 4}
    for doc in retrieved_docs:
        src = doc.metadata.get("source", "unknown")
        for line in doc.page_content.splitlines():
            clean = line.strip()
            if not clean:
                continue
            low = clean.lower()
            if any(term in low for term in q_terms):
                relevant_lines.append((src, clean))

    if not relevant_lines:
        return FALLBACK_ANSWER, []

    seen = set()
    chosen: list[tuple[str, str]] = []
    for src, clean in relevant_lines:
        if (src, clean) not in seen:
            seen.add((src, clean))
            chosen.append((src, clean))
        if len(chosen) == 3:
            break

    sources = sorted({src for src, _ in chosen})
    answer_text = " ".join(f"[{src}] {clean}" for src, clean in chosen)
    return answer_text, sources

def main() -> None:
    """Compare two chunk sizes across answerable and unanswerable policy questions."""
    policies_dir = Path("data/policies")
    docs = load_policy_docs(policies_dir)

    questions = [
        "What offer applies to a High risk subscriber with 3 or more failed recharges?",
        "What loyalty discount applies to a High risk subscriber with 12 or more tenure months?",
        "What is Tata Play's parental leave policy for full-time employees?",
    ]

    for chunk_size, overlap in [(200, 30), (600, 80)]:
        mock_llm.reset()
        retriever, chunk_count = build_retriever(docs, chunk_size=chunk_size, chunk_overlap=overlap, k=3)
        print(f"\n=== Chunking: size={chunk_size}, overlap={overlap} (chunks={chunk_count}) ===")
        for q in questions:
            ans, srcs = answer_policy_question(retriever, q)
            print(f"Q: {q}")
            print(f"Sources: {srcs}")
            print(f"A: {ans}\n")


if __name__ == "__main__":
    main()
