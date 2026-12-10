"""A temporary cosine index shared by experiments with the same replay encoder."""

from __future__ import annotations

import logging
import shutil
import tempfile

logger = logging.getLogger(__name__)


class TempChromaStore:
    def __init__(self, keep_db: bool = False):
        import chromadb

        self.keep_db = keep_db
        self.db_root = tempfile.mkdtemp(prefix="caster_index_")
        self.client = chromadb.PersistentClient(path=self.db_root)
        self.collection_name = None

    def get_collection(self, name):
        self.collection_name = name
        return self.client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.collection_name and not self.keep_db:
                self.client.delete_collection(self.collection_name)
        finally:
            close = getattr(self.client, "close", None)
            if close is not None:
                close()
            if not self.keep_db:
                try:
                    shutil.rmtree(self.db_root)
                except OSError as error:
                    logger.warning("Temporary index remains at %s: %s", self.db_root, error)


def fetch_examples(collection, ids):
    if not ids:
        return {}, {}
    rows = collection.get(ids=ids, include=["documents", "metadatas"])
    return dict(zip(rows["ids"], rows["documents"])), dict(zip(rows["ids"], rows["metadatas"]))
