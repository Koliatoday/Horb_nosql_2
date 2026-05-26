import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")

# 1. Load the dataset from parquet file
df = pd.read_parquet(INPUT_FILE)

# 2. Concetanate title and abstract fields 
texts = (
    df["title"].fillna("").astype(str)
    + " [SEP] "
    + df["abstract"].fillna("").astype(str)
).tolist()

# 3. Load allenai/specter2_base model
model = SentenceTransformer("allenai/specter2_base")

# 4. Emdeddings generation
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

# 5. Results
print(f"Number of articles: {len(texts)}")
print(f"Embedding shape: {embeddings.shape[1]}")
first_norm = np.linalg.norm(embeddings[0])
print(f"Embedding norm: {first_norm:.6f}")

# 6-7. Save embeddings in NumPy file
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"\nEmbeddings were saved into the file: {OUTPUT_FILE}")
