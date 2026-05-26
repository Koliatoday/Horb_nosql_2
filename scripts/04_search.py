"""Semantic search comparision"""

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, QueryResponse
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


TOP_K = 5
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
EMBEDDINGS_PATH = "embeddings/embeddings.npy"
PARQUET_PATH = "data/arxiv_subset.parquet"

load_dotenv()
# Load database content
DF = pd.read_parquet(PARQUET_PATH)
# Load embeddings for all vectors
EMBEDDINGS = np.load(EMBEDDINGS_PATH)


# 1. Connect to the Pinecone server, get the index and load the model
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
INDEX = pc.Index(INDEX_NAME)
MODEL = SentenceTransformer(MODEL_NAME)


# 2. Function to encode data into embeddings
def encode_query(query: str, model: SentenceTransformer) -> np.ndarray:
    """
    Encode text into a vector embedding using the SentenceTransformer model.
    """
    embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return embedding


# 3. Function for semantic search in the Pinecone index
def print_results(search_results: QueryResponse, title: str = "") -> None:
    """Helper function to print search results"""

    if title:
        print(f"\n{title}")
    if not search_results.matches:
        print("No matches found.")
        return

    for i, match in enumerate(search_results.matches, start=1):
        metadata = match.metadata
        print(f"\n[{i}] Score: {match.score:.4f}")
        print(f"Title: {metadata.get('title')}")
        print(f"Category: {metadata.get('category')}")
        print(f"Year: {metadata.get('year')}")
        abstract = metadata.get("abstract", "")
        print(f"Abstract: {abstract[:250]}...")


def semantic_search(query: str, model: SentenceTransformer) -> None:
    """
    Perform a semantic search in the Pinecone index for the provided query.
    """
    print(f"\n\nSemantic search for the query: {query}")

    query_embedding = encode_query(query, model)

    search_results = INDEX.query(
        vector=query_embedding.tolist(),
        top_k=TOP_K,
        include_metadata=True,
    )
    print_results(search_results)


# 4. Function for the filtering search in the Pinecone index.
def filtering_search(query: str, model: SentenceTransformer) -> None:
    """Perform filtering search in the Pinecone index"""

    print(f"\n\nFiltering search for the query: {query}")

    query_embedding = encode_query(query, model)

    filtered_results = INDEX.query(
        vector=query_embedding.tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter={
            "year": {"$gte": 2021},
            "category": {"$eq": "cs.LG"}
        }
    )
    print_results(filtered_results, 
                  "Search results for filter: year >= 2021 and category = cs.LG")

    results_old = INDEX.query(
        vector=query_embedding.tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter={
            "year": {"$lt": 2015}
        }
    )
    print_results(results_old, "Search results for filter: year < 2015")


# 5. Metrics comparision
def display_metric_results(result: np.ndarray, df: pd.DataFrame, title: str) -> None:
    """Helper function to display metric results"""

    print(f"\n{title}")

    for idx, res_val in enumerate(result, start=1):
        row = df.iloc[res_val]
        print(f"\n[{idx}] Title: {row['title']}")
        print(f"Category: {row['category']}")
        print(f"Year: {row['year']}")


def metrics_comparision(query: str,
                        model: SentenceTransformer,
                        embeddings: np.ndarray,
                        df: pd.DataFrame) -> None:
    """Compares Cosine, Dot Product, L2 similarity metrics"""

    query_emb = encode_query(query, model)

    print(f"\n\nMetrics comparision for the query: {query}")

    cos_sim = cosine_similarity([query_emb], embeddings)[0]
    top_cos_idx = np.argsort(cos_sim)[-5:][::-1]
    display_metric_results(top_cos_idx, df,
        f"\n**************Top-{TOP_K} results by Cosine Similarity**************")

    dot_sim = embeddings @ query_emb
    top_dot_idx = np.argsort(dot_sim)[-5:][::-1]
    display_metric_results(top_dot_idx, df,
        f"\n**************Top-{TOP_K} results by Dot Product**************")

    l2_distances = np.linalg.norm(embeddings - query_emb, axis=1)
    top_l2_idx = np.argsort(l2_distances)[:5]
    display_metric_results(top_l2_idx, df,
        f"\n**************Top-{TOP_K} results by L2 Distance**************")


if __name__ == "__main__":
    semantic_search("teaching machines to recognize objects in pictures", MODEL)
    filtering_search("reinforcement learning", MODEL)
    metrics_comparision("reinforcement learning", MODEL, EMBEDDINGS, DF)
