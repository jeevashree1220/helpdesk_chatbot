import os
import pickle
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
# ===================== PATHS =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "chatbot_data.xlsx")
INDEX_PATH = os.path.join(BASE_DIR, "tickets.faiss")
META_PATH = os.path.join(BASE_DIR, "metadata.pkl")
# ===================== LOAD DATA =====================
print("📥 Loading Excel...")
df = pd.read_excel(DATA_PATH, engine="openpyxl")
df = df.fillna("")
# Normalize column names for consistent access
df.columns = [str(c).strip().lower() for c in df.columns]
df = df.loc[:, ~df.columns.duplicated()]

print(f"Loaded rows: {len(df)}")
print(f"Normalized columns: {df.columns.tolist()}")
# ===================== EMBEDDING MODEL =====================
embedder = SentenceTransformer("all-MiniLM-L6-v2")
dimension = embedder.get_sentence_embedding_dimension()
index = faiss.IndexFlatL2(dimension)
documents = []
metadata = []
# ===================== ROW DOCUMENTS =====================
print("📄 Building row documents...")
for idx, row in df.iterrows():
   parts = []
   for col in df.columns:
       val = str(row[col]).strip()
       if val != "":
           parts.append(f"{col}: {val}")
   documents.append("\n".join(parts))
   metadata.append({"type": "row", "row": idx})
# ===================== COLUMN DOCUMENTS =====================
print("📊 Building column-summary documents...")
for col in df.columns:
   samples = (
       df[col]
       .replace("", np.nan)
       .dropna()
       .astype(str)
       .head(20)
       .tolist()
   )
   documents.append(
       f"Column: {col}\nSamples:\n" + "\n".join(samples)
   )
   metadata.append({"type": "column", "column": col})
# ===================== ENCODE =====================
print("🧠 Generating embeddings...")
emb = embedder.encode(documents, show_progress_bar=True)
emb = np.asarray(emb).astype("float32")
index.add(emb)
# ===================== SAVE =====================
faiss.write_index(index, INDEX_PATH)
with open(META_PATH, "wb") as f:
   pickle.dump(
       {
           "documents": documents,
           "metadata": metadata,
           "columns": df.columns.tolist()
       },
       f
   )
print("✅ Ingestion complete")
print("Saved:", INDEX_PATH)
print("Saved:", META_PATH)
print("Total vectors:", index.ntotal)