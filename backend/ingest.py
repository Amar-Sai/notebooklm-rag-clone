from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import numpy as np

from backend.utils import normalize_text

model = SentenceTransformer("all-MiniLM-L6-v2")


def load_pdf(path: str) -> list[str]:
    reader = PdfReader(path)
    full_text = ""

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            full_text += normalize_text(extracted) + "\n"

    if not full_text.strip():
        raise ValueError("No extractable text found in PDF.")

    return split_text(full_text)


def split_text(text: str, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []

    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def embed_chunks(chunks: list[str]) -> np.ndarray:
    if not chunks:
        raise ValueError("No chunks to embed.")

    embeddings = []
    for chunk in tqdm(chunks, desc="Embedding chunks"):
        embeddings.append(model.encode(chunk))

    return np.array(embeddings)
