"""Chunking functions for processing arXiv articles"""

import os
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


BATCH_SIZE = 200
VECTOR_DIM = 768
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30
MODEL_NAME = "allenai/specter2_base"
INDEX_NAME_FIXED = "arxiv-chunks-fixed"
INDEX_NAME_SEMANTIC = "arxiv-chunks-semantic"

# 2. Functions for fixed-size, semantic chunking.
def fixed_chunking(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into fixed-size chunks"""
    splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    length_function=len,
    separators=["\\n\\n", "\\n", ". ", " ", ""])

    chunks = splitter.split_text(text)

    return chunks


def semantic_chunking(text: str,
                      threshold: float = 0.7,
                      min_chunk_size: int = 50) -> list[str]:
    """
    Split text into semantically coherent chunks based on
    cosine similarity of sentence embeddings.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")

    sentences = [s.strip() for s in text.replace("\\n", " ").split(".") if s.strip()]
    if len(sentences) < 2:
        return sentences

    embeddings = model.encode(sentences, normalize_embeddings=True)

    similarities = [
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ]

    chunks, current_chunk = [], [sentences[0]]
    for i, sim in enumerate(similarities):
        if sim < threshold and len(" ".join(current_chunk)) >= min_chunk_size:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = [sentences[i + 1]]
        else:
            current_chunk.append(sentences[i + 1])

    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")

    return chunks


def create_chunk_object(chunk_txt: str,
                        chunk_id: int,
                        chunk_method: str,
                        df_row: pd.Series,
                        model: SentenceTransformer) -> list[dict]:
    """Create an object with chunk embbedding and article metadata"""

    chunk_emb = model.encode(
        chunk_txt,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    obj = {
        "id": f"{chunk_method}__{chunk_id}_{df_row['id']}",
        "values": chunk_emb.tolist(),
        "metadata": {
                "arxiv_id":   str(df_row["id"]),
                "title":      str(df_row["title"]),
                "chunk_text": chunk_txt,
                "chunk_idx":  chunk_id,
                "year":       int(df_row["year"]),
                "category":   str(df_row["category"]),
            }
    }
    return obj


def create_index(index_name: str, vector_dim: int, pc: Pinecone) -> Pinecone.Index:
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=vector_dim,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )
        # Wait for the index creation
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(index_name)


def load_to_index(objs: list[dict],
                  index: Pinecone.Index,
                  batch_size: int = BATCH_SIZE) -> None:

    total_objects = len(objs)

    for start_idx in tqdm(range(0, total_objects, batch_size),
        desc="Uploading chunks objects grouped in batches to index"):

        end_idx = min(start_idx + batch_size, total_objects)
        batch = objs[start_idx:end_idx]

        index.upsert(vectors=batch)


def search_chunks(query: str, index: Pinecone.Index, model: SentenceTransformer) -> None:

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    results = index.query(
        vector=query_embedding.tolist(),
        top_k=5,
        include_metadata=True)

    print(f"\n For query: {query} - top 5 search results:")
    for rank, match in enumerate(results.matches, start=1):
        metadata = match.metadata
        print(f"\n[{rank}] Score: {match.score:.4f}")
        print(f"Title: {metadata.get('title')}")
        print(f"Chunk text: {metadata.get('chunk_text')}")


def generate_chunks_objects(df: pd.DataFrame, model: SentenceTransformer) -> tuple[list[dict], list[dict]]:
    fixed_objs = []
    semantic_objs = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing papers abstracts"):
        abstract = row["abstract"]

        # Fixed-size chunking
        fixed_chunks = fixed_chunking(abstract, CHUNK_SIZE, CHUNK_OVERLAP)

        # Semantic chunking
        semantic_chunks = semantic_chunking(abstract)

        # Create chunk objects with metadata and embeddings
        for chunk_id, chunk in enumerate(fixed_chunks):
            fixed_chunk_obj = create_chunk_object(chunk, chunk_id, "fixed", row, model)
            fixed_objs.append(fixed_chunk_obj)

        for chunk_id, chunk in enumerate(semantic_chunks):
            semantic_chunk_obj = create_chunk_object(chunk, chunk_id, "semantic", row, model)
            semantic_objs.append(semantic_chunk_obj)

    return fixed_objs, semantic_objs


def main():
    """Main function to execute the chunking, indexing and searching process"""

    # Lists for storing chunks objects
    fixed_objs = []
    semantic_objs = []

    # Load papers dataset, model and connect to Pinecone 
    load_dotenv()
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet("data/arxiv_subset.parquet")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # 1. Choose 30 articles with the longest abstract
    df["abstract_length"] = df["abstract"].astype(str).apply(lambda x: len(x.split()))
    df = df.sort_values(by="abstract_length", ascending=False).head(30).reset_index(drop=True)
    abstract_max_len = len(df.loc[0, "abstract"])

    # 2, 4. Create chunk objects with metadata and embeddings
    fixed_objs, semantic_objs = generate_chunks_objects(df, model)

    # 3. Create Pinecone indexes for fixed and semantic chunks
    index_fixed = create_index(INDEX_NAME_FIXED, VECTOR_DIM, pc)
    index_semantic = create_index(INDEX_NAME_SEMANTIC, VECTOR_DIM, pc)

    # 5. Load chunks objects to the corresponding Pinecone index
    load_to_index(fixed_objs, index_fixed)
    load_to_index(semantic_objs, index_semantic)

    queries = ["initial photon spectrum",
               "neural network architecture for image classification",
               "climate change impact on marine biodiversity"]
    
    print("\n\n *********** Search results for fixed-size chunks index ***********")
    for query in queries:
        search_chunks(query, index_fixed, model)

    print("\n\n *********** Search results for semantic chunks index ***********")
    for query in queries:
        search_chunks(query, index_semantic, model)


if __name__ == "__main__":
    main()
