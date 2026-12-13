"""Index bundled policy documents and expose a local retrieval tool."""

import asyncio
import re
from pathlib import Path
from typing import TypedDict

import chromadb
from langchain_core.tools import BaseTool, tool
from sentence_transformers import SentenceTransformer


class PolicyChunk(TypedDict):
    id: str
    source: str
    section: str
    text: str


def policy_chunks(path: Path, model: SentenceTransformer) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    sections = re.split(r"(?m)^##\s+(.+?)\s*$", path.read_text(encoding="utf-8"))
    for section, body in zip(sections[1::2], sections[2::2], strict=True):
        tokens = model.tokenizer.encode(body.strip(), add_special_tokens=False, truncation=False)
        # Leave space within MiniLM's 256-token window for the heading and special tokens.
        for offset in range(0, len(tokens), 170):
            part = tokens[offset:offset + 200]
            text = body.strip() if len(tokens) <= 200 else model.tokenizer.decode(part)
            chunks.append({
                "id": f"{path.stem}-{len(chunks) + 1}",
                "source": path.name,
                "section": section.strip(),
                "text": text,
            })
            if offset + 200 >= len(tokens):
                break
    return chunks


class PolicyIndex:
    def __init__(self, docs: Path, model_path: str) -> None:
        self.model = SentenceTransformer(model_path, device="cpu")
        chunks = [chunk for path in sorted(docs.glob("*.md")) for chunk in policy_chunks(path, self.model)]
        if not chunks:
            raise RuntimeError("No policy sections were found.")

        self.client = chromadb.EphemeralClient()
        self.collection = self.client.get_or_create_collection(
            "helpdesk-policies", embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        self.collection.upsert(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{"source": chunk["source"], "section": chunk["section"]} for chunk in chunks],
            embeddings=self.model.encode(
                [f'{chunk["section"]}\n{chunk["text"]}' for chunk in chunks],
                normalize_embeddings=True,
            ).tolist(),
        )
        self.encode_lock = asyncio.Lock()

    async def search(self, query: str) -> list[PolicyChunk]:
        async with self.encode_lock:
            return await asyncio.to_thread(self._search, query)

    def _search(self, query: str) -> list[PolicyChunk]:
        vector = self.model.encode(query, normalize_embeddings=True).tolist()
        result = self.collection.query(
            query_embeddings=[vector], n_results=4, include=["metadatas", "documents"]
        )
        documents = result["documents"]
        metadata = result["metadatas"]
        if documents is None or metadata is None:
            raise RuntimeError("Policy index returned incomplete results.")
        return [
            {"id": chunk_id, "source": str(meta["source"]), "section": str(meta["section"]), "text": text}
            for chunk_id, text, meta in zip(result["ids"][0], documents[0], metadata[0], strict=True)
        ]

    def search_tool(self) -> BaseTool:
        @tool
        async def search_policies(query: str) -> list[PolicyChunk]:
            """Find relevant HR and IT policy excerpts with their filenames and sections."""
            return await self.search(query)

        return search_policies
