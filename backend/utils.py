import os
import hashlib

def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)

def file_hash(path: str) -> str:
    """Generate a stable hash for a file (used to avoid re-indexing)."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def normalize_text(text: str) -> str:
    """Basic cleanup for extracted PDF text."""
    return (
        text.replace("\n", " ")
            .replace("\t", " ")
            .strip()
    )
