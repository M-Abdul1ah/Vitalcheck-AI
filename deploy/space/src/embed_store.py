"""
Builds the vector database (run once, or whenever data/ changes).
Text files in data/ -> chunks -> embeddings -> ChromaDB (saved in chroma_db/).
"""
import threading
from functools import lru_cache
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "dermatology"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class LazySentenceTransformerEmbeddingFunction(embedding_functions.SentenceTransformerEmbeddingFunction):
    """Same embedding function, but the model is loaded on first use, not at import.

    The app imports this module while rendering the page; loading the sentence
    transformer there blocked the first user for ~50-150 seconds. Chroma requires
    an embedding-function object with name()/get_config(), so we subclass the
    built-in provider and defer its constructor until a real embedding is needed.
    """

    def __init__(self, model_name: str = MODEL_NAME, **kwargs):
        self.model_name = model_name
        self.device = kwargs.pop("device", "cpu")
        self.normalize_embeddings = kwargs.pop("normalize_embeddings", False)
        self.kwargs = kwargs
        self._loaded = False

    def _ensure_loaded(self):
        if not self._loaded:
            super().__init__(
                model_name=self.model_name,
                device=self.device,
                normalize_embeddings=self.normalize_embeddings,
                **self.kwargs,
            )
            self._loaded = True

    def __call__(self, input):
        self._ensure_loaded()
        return super().__call__(input)

    @staticmethod
    def build_from_config(config: dict):
        """Rebuild from a stored Chroma config without loading the model."""
        return LazySentenceTransformerEmbeddingFunction(
            model_name=config.get("model_name", MODEL_NAME),
            device=config.get("device", "cpu"),
            normalize_embeddings=config.get("normalize_embeddings", False),
            **(config.get("kwargs") or {}),
        )


# Same model as test_embeddings.py, so meaning -> vector works the same way.
embed_fn = LazySentenceTransformerEmbeddingFunction()

_warm_lock = threading.Lock()
_warmed_up = False


def warm_up():
    """Load the embedding model in a background thread; return immediately."""
    global _warmed_up
    with _warm_lock:
        if _warmed_up:
            return
        _warmed_up = True

    def _load():
        try:
            embed_fn(["warm up"])
        except Exception:
            pass  # the first real request retries if warm-up failed

    threading.Thread(target=_load, name="kb-embedding-warmup", daemon=True).start()


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(name=COLLECTION, embedding_function=embed_fn)


def load_chunks():
    """One chunk = one paragraph (blank-line separated) in each .txt file."""
    chunks, ids, metas = [], [], []
    for file in DATA_DIR.glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        for i, block in enumerate(text.split("\n\n")):
            block = block.strip()
            if block:
                chunks.append(block)
                ids.append(f"{file.stem}-{i}")
                metas.append({"source": file.name})
    return chunks, ids, metas


def build():
    collection = get_collection()
    chunks, ids, metas = load_chunks()
    collection.upsert(documents=chunks, ids=ids, metadatas=metas)
    print(f"Stored {len(chunks)} chunks in ChromaDB.")


if __name__ == "__main__":
    build()