"""Embedding backends: ONNX (EmbeddingGemma 2, text+audio) with ST fallback."""

import subprocess
from pathlib import Path

import numpy as np

from config import APP_CONFIG

AUDIO_SAMPLE_RATE = 16000
# 30s of audio yields ~749 soft tokens (cap is 750).
AUDIO_WINDOW_SECONDS = 30.0


def decode_audio_16k(path: str | Path) -> np.ndarray:
    """Decode any audio/video file to mono 16kHz float32 via ffmpeg."""
    out = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "1", "-ar", str(AUDIO_SAMPLE_RATE), "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(out.stdout, dtype=np.float32)


class OnnxEmbedder:
    """EmbeddingGemma 2 via ONNX Runtime (text + audio towers)."""

    def __init__(self, model_dir: str, onnx_file: str | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self._model_dir = Path(model_dir)
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)

        candidates = []
        if onnx_file:
            candidates.append(Path(model_dir) / onnx_file)
        candidates += [
            Path(model_dir) / "onnx" / "model_q4.onnx",
            Path(model_dir) / "onnx" / "model_quantized.onnx",
        ]
        model_path = next((p for p in candidates if p.exists()), None)
        if model_path is None:
            raise FileNotFoundError(
                f"No ONNX model found in {model_dir}/onnx "
                "(expected model_q4.onnx or model_quantized.onnx)"
            )

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path), sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self._model_path = model_path
        self._batch_size = 16
        self._audio = None  # lazily loaded (feature_extractor, session, token str)

    @property
    def dimension(self) -> int:
        for out in self._session.get_outputs():
            if out.name == "sentence_embedding":
                return int(out.shape[-1])
        return 768

    def encode(
        self,
        texts: list[str],
        normalize: bool = True,
        prompt: str | None = None,
    ) -> np.ndarray:
        """Embed texts; ``prompt`` is prepended to each input (task prefix)."""
        if prompt:
            texts = [prompt + t for t in texts]

        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            enc = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=8192,
                return_tensors="np",
            )
            empty = np.zeros((0, 512), dtype=np.float32)
            feed = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
                "image_features": empty,
                "video_features": empty,
                "audio_features": empty,
            }
            emb = self._session.run(["sentence_embedding"], feed)[0]
            outputs.append(emb.astype(np.float32))

        result = np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 768), dtype=np.float32)
        if normalize and len(result):
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            result = result / norms
        return result

    # -- audio ---------------------------------------------------------

    def _load_audio(self):
        """Lazily load the audio feature extractor + q4 audio encoder."""
        if self._audio is not None:
            return self._audio
        import onnxruntime as ort
        from transformers import AutoFeatureExtractor

        candidates = [
            self._model_dir / "onnx" / "audio_encoder_q4.onnx",
            self._model_dir / "onnx" / "audio_encoder_quantized.onnx",
        ]
        enc_path = next((p for p in candidates if p.exists()), None)
        if enc_path is None:
            raise FileNotFoundError(
                f"No audio encoder ONNX found in {self._model_dir}/onnx"
            )
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(enc_path), sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feature_extractor = AutoFeatureExtractor.from_pretrained(str(self._model_dir))
        audio_token_str = self._tokenizer.convert_ids_to_tokens(258881)
        self._audio = (feature_extractor, session, audio_token_str)
        return self._audio

    def embed_audio(self, waveforms: list[np.ndarray]) -> np.ndarray:
        """Embed 16kHz mono waveforms into the shared 768-dim space.

        Each waveform becomes ``<|audio>`` + N soft-token placeholders +
        ``<audio|>`` in the text stream, with N frames of audio features
        from the audio tower merged in by the main model.
        """
        feature_extractor, audio_session, audio_token_str = self._load_audio()
        tok = self._tokenizer

        outputs: list[np.ndarray] = []
        for waveform in waveforms:
            feat = feature_extractor(
                waveform[np.newaxis, :].astype(np.float32),
                sampling_rate=AUDIO_SAMPLE_RATE,
                return_tensors="np",
            )
            inf = feat["input_features"].astype(np.float32)
            infm = feat["input_features_mask"]

            audio_feats = audio_session.run(
                None, {"input_features": inf, "input_features_mask": infm}
            )[0].astype(np.float32)

            # Soft-token count: two stride-2 convs over mel frames, capped at 750.
            n = inf.shape[1]
            for _ in range(2):
                n = (n + 2 - 3) // 2 + 1
            n_tokens = min(n, audio_feats.shape[0], 750)
            if n_tokens < 1:
                continue

            text = tok.boa_token + audio_token_str * n_tokens + tok.eoa_token
            enc = tok(text, return_tensors="np")
            emb = self._session.run(
                ["sentence_embedding"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                    "image_features": np.zeros((1, 512), dtype=np.float32),
                    "video_features": np.zeros((1, 512), dtype=np.float32),
                    "audio_features": audio_feats[:n_tokens],
                },
            )[0]
            outputs.append(emb[0].astype(np.float32))

        if not outputs:
            return np.zeros((0, 768), dtype=np.float32)
        result = np.stack(outputs, axis=0)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return result / norms


class CactusEmbedder:
    """Needle 3 (Cactus Compute) text embeddings — tiny on-device model."""

    def __init__(self):
        import cactus

        self._needle = cactus.Needle()
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._dim = len(self._needle.embed("dimension probe"))
        return self._dim

    def encode(
        self,
        texts: list[str],
        normalize: bool = True,
        prompt: str | None = None,
    ) -> np.ndarray:
        # Needle has no task-prefix concept; prompts are ignored.
        vectors = np.asarray(
            [self._needle.embed(t) for t in texts], dtype=np.float32
        )
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if normalize and len(vectors):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
        return vectors


class SentenceTransformerEmbedder:
    """Fallback: sentence-transformers model (e.g. all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        if hasattr(self._model, "get_embedding_dimension"):
            return self._model.get_embedding_dimension()
        return self._model.get_sentence_embedding_dimension()

    def encode(
        self,
        texts: list[str],
        normalize: bool = True,
        prompt: str | None = None,
    ) -> np.ndarray:
        if prompt:
            texts = [prompt + t for t in texts]
        vectors = self._model.encode(
            texts, normalize_embeddings=normalize, batch_size=32, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class FastEmbedEmbedder:
    """Fast ONNX embeddings via fastembed (e.g. BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    @property
    def dimension(self) -> int:
        return self._model.embedding_size

    def encode(
        self,
        texts: list[str],
        normalize: bool = True,
        prompt: str | None = None,
    ) -> np.ndarray:
        if prompt:
            texts = [prompt + t for t in texts]
        vectors = list(self._model.embed(texts, batch_size=256))
        arr = np.asarray([np.asarray(v, dtype=np.float32) for v in vectors])
        if normalize:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        return arr


def get_embedder():
    """Return the configured embedder (cached by caller)."""
    if APP_CONFIG.embedding_backend == "cactus":
        return CactusEmbedder()
    if APP_CONFIG.embedding_backend == "fastembed":
        return FastEmbedEmbedder(APP_CONFIG.embedding_fastembed_model)
    if APP_CONFIG.embedding_backend == "roberta":
        return SentenceTransformerEmbedder(APP_CONFIG.embedding_roberta_model)
    if APP_CONFIG.embedding_backend == "onnx":
        onnx_dir = Path(APP_CONFIG.embedding_onnx_dir)
        if not (onnx_dir / "tokenizer.json").exists():
            raise FileNotFoundError(
                f"ONNX embedding model not found at {onnx_dir}. "
                "Download it or set EMBEDDING_BACKEND=st."
            )
        return OnnxEmbedder(str(onnx_dir), APP_CONFIG.embedding_onnx_file)
    return SentenceTransformerEmbedder(APP_CONFIG.embedding_model)
