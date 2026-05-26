"""Hybrid search implementation"""

import numpy as np
import os
import pandas as pd
from collections import defaultdict
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


TOP_K = 5
BATCH_SIZE = 200
VECTOR_DIM = 768
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"


def bm25_search(query: str, 
                bm25: BM25Okapi,
                df: pd.DataFrame,
                top_k: int = TOP_K):

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        row = df.iloc[idx]
        results.append({
            "id": f"paper_{idx}",
            "score": float(scores[idx]),
            "title": row["title"],
            "authors": row["authors"],
            "abstract": row["abstract"]
        })

    return results


def vector_search(query: str,
                  model: SentenceTransformer,
                  index: Pinecone.Index,
                  top_k: int = TOP_K):

    matches = []

    query_embedding = model.encode(query,
                                   normalize_embeddings=True,
                                   convert_to_numpy=True)

    results = index.query(
        vector=query_embedding.tolist(),
        top_k=top_k,
        include_metadata=True,
    )

    for match in results.matches:
        metadata = match.metadata
        matches.append({
            "id": match.id,
            "score": float(match.score),
            "title": metadata.get("title"),
            "authors": metadata.get("authors"),
            "abstract": metadata.get("abstract")
        })

    return matches


def reciprocal_rank_fusion(
    bm25_results,
    vector_results,
    top_k: int = TOP_K,
):
    # RRF parameter to control the influence of ranks
    k = 60
    document_map = {}
    fused_results = []
    rrf_scores = defaultdict(float)

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]
        rrf_scores[doc_id] += 1 / (k + rank)
        document_map[doc_id] = result

    for rank, result in enumerate(vector_results, start=1):
        doc_id = result["id"]
        rrf_scores[doc_id] += 1 / (k + rank)
        document_map[doc_id] = result

    ranked_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True )

    for doc_id, rrf_score in ranked_docs[:top_k]:
        result = document_map[doc_id].copy()
        result["score"] = rrf_score
        fused_results.append(result)

    return fused_results


def hybrid_search(query: str,
                 bm25: BM25Okapi,
                 df: pd.DataFrame,
                 model: SentenceTransformer,
                 index: Pinecone.Index,
                 top_k: int = TOP_K):
    """Hybrid search implementation"""
    bm25_results = bm25_search(query, bm25, df, top_k=TOP_K )
    vector_results = vector_search(query, model, index, top_k=TOP_K)
    fused_results = reciprocal_rank_fusion(bm25_results,
                                           vector_results,\
                                           top_k=top_k)
    return fused_results


def print_results(results):

    for rank, result in enumerate(results, start=1):
        print(f"\n[{rank}] Score: {result['score']:.4f}")
        print(f"Title: {result['title']}")
        print(f"Authors: {result['authors']}")
        print(f"Abstract: {result['abstract'][:250]} ...")


def main():
    """Main function for hybrid search implementation"""

    # Load papers dataset, model and connect to Pinecone 
    load_dotenv()
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet("data/arxiv_subset.parquet")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    # 1. Based on the articles titles and annotations generate BM25 index.
    df["search_text"] = (df["title"].fillna("").astype(str) +
                        " " + df["abstract"].fillna("").astype(str))
    tokenized_corpus = [text.lower().split() for text in df["search_text"]]
    bm25 = BM25Okapi(tokenized_corpus)

    # 6. Search example
    search_queries = ["BERT fine-tuning",
                      "Yann LeCun convolutional networks",
                      "making computers understand human emotions from text"]

    for query in search_queries:
        bm25_results = bm25_search(query, bm25, df)
        vector_results = vector_search(query, model, index)
        hybrid_results = hybrid_search(query, bm25, df, model, index)

        print(f"\n\n===========================================================")
        print(f"For the querry: {query}")
        print(f"===========================================================")

        print(f"\n\n***************** BM25 search results *****************")
        print_results(bm25_results)

        print(f"\n\n***************** Vector search results *****************")
        print_results(vector_results)

        print(f"\n\n***************** Hybrid search results *****************")
        print_results(hybrid_results)


if __name__ == "__main__":
    main()
