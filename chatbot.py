import os
import pickle
import re
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import ollama
# ===================== PATHS =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "chatbot_data.xlsx")
INDEX_PATH = os.path.join(BASE_DIR, "tickets.faiss")
META_PATH = os.path.join(BASE_DIR, "metadata.pkl")
# ===================== LOAD EXCEL =====================
df = pd.read_excel(DATA_PATH, engine="openpyxl")
df = df.fillna("")
df.columns = [str(c).strip().lower() for c in df.columns]
# ===================== LOAD VECTOR INDEX =====================
index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "rb") as f:
   store = pickle.load(f)
documents = store["documents"]
columns = store["columns"]
# ===================== EMBEDDER =====================
embedder = SentenceTransformer("all-MiniLM-L6-v2")
def embed(text):
   vec = embedder.encode([text])
   return np.asarray(vec).astype("float32")
# ===================== SEMANTIC SEARCH =====================
def semantic_search(query, top_k=5):
   qv = embed(query)
   distances, ids = index.search(qv, top_k)
   results = []
   for i in ids[0]:
       if 0 <= i < len(documents):
           results.append(documents[i])
   return results
# ===================== STRUCTURED QUERY LOGIC =====================
KEYWORDS = [
   "vin", "ticketnumber", "requestno", "status", "priority",
   "username", "classificationcode", "model", "country",
   "partnumber", "categoryname", "openremark", "clsremark"
]
def looks_structured(q):
   q = q.lower()
   return any(k in q for k in KEYWORDS)
def parse_filters(query):
   q = query.lower()
   filters = {}
   patterns = {
       "vin": r"vin[:= ]+([A-Za-z0-9\-]+)",
       "ticketnumber": r"ticket(?:number|no)?[:= ]+([A-Za-z0-9\/\-]+)",
       "requestno": r"requestno[:= ]+([A-Za-z0-9\/\-]+)",
       "username": r"(?:user|username)[:= ]+([A-Za-z0-9\.\-_]+)",
       "model": r"model[:= ]+([A-Za-z0-9\.\-_]+)",
       "partnumber": r"(?:partnumber|part number|pnc)[:= ]+([A-Za-z0-9\.\-_]+)",
       "openremark": r"openremark[:= ]+([A-Za-z0-9\.\-_\s]+)",
       "clsremark": r"clsremark[:= ]+([A-Za-z0-9\.\-_\s]+)",
   }
   for key, pattern in patterns.items():
       m = re.search(pattern, q)
       if m:
           filters[key] = m.group(1).strip()
   return filters
def structured_answer(query):
   filters = parse_filters(query)
   df_temp = df.copy()
   for key, value in filters.items():
       if key in df.columns:
           df_temp = df_temp[
               df_temp[key].astype(str).str.contains(value, case=False)
           ]
   if df_temp.empty:
       return "No matching records found."
   # show useful columns
   display_cols = [
       c for c in [
           "ticketnumber", "requestno", "vin", "model",
           "status", "priority", "username", "classificationcode",
           "partnumber", "categoryname", "openremark", "clsremark"
       ]
       if c in df.columns 
   ]
   return df_temp[display_cols].head(50) 
# ===================== COMBINED FINAL ANSWER =====================
def generate_answer(query):
   # Structured path
   if looks_structured(query):
       return structured_answer(query)
   # RAG path
   results = semantic_search(query)
   context = "\n\n---\n\n".join(results)
   prompt = f"""
You are an OEM Helpdesk Admin Assistant.
Use ONLY the following ticket context.
CONTEXT:
{context}
QUESTION:
{query}
Answer clearly and professionally.
"""
   response = ollama.chat(
       model="llama3",
       messages=[{"role": "user", "content": prompt}]
   )
   return response["message"]["content"]