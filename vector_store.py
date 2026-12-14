import sqlite3
from typing import Dict, List

import sqlite_vec
from fastembed import TextEmbedding


class VectorStore:
    def __init__(
        self,
        db_path: str = "vectors.db",
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
        embed_dim: int = 384,
    ) -> None:
        self.db_path = db_path
        self.embed_dim = embed_dim
        self.embedder = TextEmbedding(model_name=embed_model_name)
        self.conn = self._connect()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                    embedding float[{self.embed_dim}]
                )
                """
            )

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
        words = text.split()
        step = max(1, chunk_size - overlap)
        return [
            " ".join(words[i : i + chunk_size]).strip()
            for i in range(0, len(words), step)
            if words[i : i + chunk_size]
        ]

    def add_document(
        self,
        source: str,
        text: str,
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> int:
        chunks = self.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0

        embeddings = list(self.embedder.embed(chunks))

        with self.conn:
            for content, emb in zip(chunks, embeddings):
                cur = self.conn.execute(
                    "INSERT INTO chunks (source, content) VALUES (?, ?)",
                    (source, content),
                )
                self.conn.execute(
                    "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                    (cur.lastrowid, sqlite_vec.serialize_float32(emb.tolist())),
                )
        return len(chunks)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        q_emb = list(self.embedder.embed([query]))[0].tolist()
        rows = self.conn.execute(
            """
            SELECT c.id, c.source, c.content, v.distance
            FROM vec_chunks v
            JOIN chunks c ON c.id = v.rowid
            WHERE v.embedding MATCH ?
              AND k = ?
            ORDER BY v.distance
            """,
            (sqlite_vec.serialize_float32(q_emb), top_k),
        ).fetchall()

        return [
            {"id": r[0], "source": r[1], "content": r[2], "distance": float(r[3])}
            for r in rows
        ]

    def list_sources(self) -> List[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT source FROM chunks ORDER BY source"
        ).fetchall()
        return [r[0] for r in rows]

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def clear(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM vec_chunks")
            self.conn.execute("DELETE FROM chunks")

    def close(self) -> None:
        self.conn.close()