import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for RAG text chunking.

    Guidelines:
        - 128-256 tokens per chunk
        - 20-32 tokens of overlap between chunks
    """

    min_chunk_tokens: int = 128
    max_chunk_tokens: int = 256
    min_chunk_overlap_tokens: int = 20
    max_chunk_overlap_tokens: int = 32

    @property
    def chunk_size(self) -> int:
        return self.max_chunk_tokens

    @property
    def chunk_overlap(self) -> int:
        return self.max_chunk_overlap_tokens


CHUNKING_CONFIG = ChunkingConfig()


@dataclass(frozen=True)
class AppConfig:
    """Application-level settings for storage, embeddings, and retrieval."""

    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql+psycopg://localhost:5432/iit_patna"
    )
    qdrant_url: str | None = os.getenv("QDRANT_URL")
    qdrant_path: str = os.getenv("QDRANT_PATH", "./qdrant_data")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "heritage_chunks")
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "roberta")  # roberta | fastembed | onnx | cactus | st
    embedding_fastembed_model: str = os.getenv(
        "EMBEDDING_FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"
    )
    embedding_roberta_model: str = os.getenv(
        "EMBEDDING_ROBERTA_MODEL", "BAAI/bge-small-en-v1.5"
    )
    # BGE models benefit from an instruction prefix on search queries only.
    embedding_query_instruction: str = os.getenv(
        "EMBEDDING_QUERY_INSTRUCTION",
        "Represent this sentence for searching relevant passages: ",
    )
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_onnx_dir: str = os.getenv(
        "EMBEDDING_ONNX_DIR", "./models/embeddinggemma-2-ONNX"
    )
    embedding_onnx_file: str | None = os.getenv("EMBEDDING_ONNX_FILE") or None
    embedding_query_prefix: str = os.getenv(
        "EMBEDDING_QUERY_PREFIX", "task: search result | query: "
    )
    embedding_doc_prefix: str = os.getenv(
        "EMBEDDING_DOC_PREFIX", "title: none | text: "
    )
    upload_dir: str = os.getenv("UPLOAD_DIR", "./uploads")
    chat_top_k: int = int(os.getenv("CHAT_TOP_K", "5"))
    upload_sample_k: int = int(os.getenv("UPLOAD_SAMPLE_K", "3"))
    retrieval_top_n: int = int(os.getenv("RETRIEVAL_TOP_N", "20"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    cohere_api_key: str | None = os.getenv("COHERE_API_KEY")
    cohere_model: str = os.getenv("COHERE_MODEL", "tiny-aya-global")
    cohere_max_tokens: int = int(os.getenv("COHERE_MAX_TOKENS", "1024"))
    cohere_temperature: float = float(os.getenv("COHERE_TEMPERATURE", "0.3"))


APP_CONFIG = AppConfig()
