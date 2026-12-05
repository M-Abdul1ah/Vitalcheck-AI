"""The KB embedding model must not load on import; warm-up must be non-blocking."""
import importlib.util
import sys
import threading
import time
import types
from pathlib import Path

MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def load_module_with_fake_chromadb(monkeypatch):
    created = []

    ef_module = types.ModuleType("chromadb.utils.embedding_functions")

    class FakeEmbeddingFunction:
        def __init__(self, model_name=None, **kwargs):
            created.append(model_name)
            self.model_name = model_name
            self.device = kwargs.get("device", "cpu")
            self.normalize_embeddings = kwargs.get("normalize_embeddings", False)
            self.kwargs = kwargs

        def __call__(self, input):
            return [[0.0] for _ in input]

        @staticmethod
        def name():
            return "sentence_transformer"

    ef_module.SentenceTransformerEmbeddingFunction = FakeEmbeddingFunction
    utils = types.ModuleType("chromadb.utils")
    utils.embedding_functions = ef_module
    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = object
    chromadb.utils = utils

    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.utils", utils)
    monkeypatch.setitem(sys.modules, "chromadb.utils.embedding_functions", ef_module)

    path = Path(__file__).resolve().parents[1] / "src" / "embed_store.py"
    spec = importlib.util.spec_from_file_location("lazy_embed_store_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, created


def test_import_does_not_construct_sentence_transformer(monkeypatch):
    module, created = load_module_with_fake_chromadb(monkeypatch)

    assert created == [], "importing embed_store must not load the model"

    module.embed_fn(["hello"])
    assert created == [MODEL], "the model loads on first use, exactly once"
    module.embed_fn(["again"])
    assert created == [MODEL], "the model is cached after first use"


def test_warm_up_loads_model_in_background_without_blocking(monkeypatch):
    module, created = load_module_with_fake_chromadb(monkeypatch)

    start = time.perf_counter()
    module.warm_up()
    assert time.perf_counter() - start < 1.0, "warm_up must return immediately"

    deadline = time.perf_counter() + 10
    while not created and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert created == [MODEL], "the background thread loads the model once"
