from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_query(query: str):
    return model.encode([query])

def build_prompt(context_chunks: list[str], question: str) -> str:
    context = "\n\n".join(context_chunks)
    return f"""
You are an assistant that answers ONLY from the given context.

If the answer is not present, say:
"Not found in the provided document."

Context:
{context}

Question:
{question}

Answer:
"""
