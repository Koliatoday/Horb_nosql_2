import os
import numpy as np
import pandas as pd
import time

from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200


# Connect to the pinecone server 
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# 1. Index creation
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
    )

# Wait for the index creation
while not pc.describe_index(INDEX_NAME).status["ready"]:
    time.sleep(1)

index = pc.Index(INDEX_NAME)

# 2. Data downloading
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

if len(df) != len(embeddings):
    raise ValueError(
        f"Data length {len(df)} does not match embeddings number {len(embeddings)}")

print("Loading data to the Pinecone index...")

for start_idx in tqdm(range(0, len(df), BATCH_SIZE)):

    batch_vectors = []
    end_idx = min(start_idx + BATCH_SIZE, len(df))

    for i in range(start_idx, end_idx):
        row = df.iloc[i]

        vector = {
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"])[:500],
                "authors": str(row["authors"])[:200],
                "year": int(row["year"]),
                "category": str(row["category"]),
            }
        }

        batch_vectors.append(vector)

    # 4. Loading the batch of vectors to the Pinecone index
    index.upsert(vectors=batch_vectors, show_progress=True)

# 5. Total vectors count in the index
stats = index.describe_index_stats()
total_vectors = stats["total_vector_count"]
print(f"Total vectors in the index: {total_vectors}")
