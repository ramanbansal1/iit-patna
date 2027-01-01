# IIT Patna Heritage RAG — Problems & Status Log

## Fixed

### Citations / references
- **Duplicate citations**: every retrieved chunk got its own `(i)` line, so 5 chunks from one source produced 5 identical Sources entries. Fixed by grouping chunk hits per unique normalized URL — one citation per source.
- **Dedup broke numbering**: an earlier URL-dedup attempt desynced context indices `[i]` from the Sources list (model cited `[3]`/`[4]` with no matching entry). Fixed by building context items, citation lines, and the `citations` JSON array from the same ordered list.
- **Model hallucinated its own Sources section**: context headers contained URLs, so the LLM mimicked the format and wrote a second markdown-link bibliography. Fixed by stripping URLs from context headers, forbidding reference sections in the system prompt, and regex-stripping any trailing Sources/References block from output.
- **Irrelevant web results**: DuckDuckGo/Wikipedia returned off-topic hits ("Bondi Beach shooting", "Tiger") for heritage queries. Fixed with `relevant_web_results()` — drops hits sharing no ≥4-char content word with the query and dedupes by URL.
- **Frontend/backend format mismatch**: backend emitted `(1) label — url` lines that `richtext.tsx` couldn't parse. Fixed by returning a structured `citations` array (`index/label/url/kind`) used for both inline `[i]` links and the Sources list.

### Frontend migration
- Gradio UI replaced with React/Vite (`npm run dev`, port 5173, `/api` proxy → :8000). `frontend/app.py`, `requirements.txt`, and the gradio venv packages removed.
- Per-message actions added under each assistant reply: copy, read-aloud (Web Speech API), 👍/👎 feedback → `POST /feedback` → Postgres `feedback` table, mic input via browser `SpeechRecognition`.
- Dashboard removed entirely (route, page, analytics components); nav is Chat / Upload / Gallery.

### File upload & type detection
- `POST /source/file` multipart endpoint + `source_files` table + `backend/uploads/` storage + `GET /files`, `GET /files/{id}/raw`.
- Magic-byte detection (PDF, ZIP/Office, PNG/JPEG/GIF/WEBP, ID3/OggS/fLaC, RIFF→WAVE, ftyp boxes) with extension + UTF-8 fallback.
- HTML link uploads auto-discover embedded documents (`.pdf/.docx/...`) and ingest up to 3 of them.
- Gallery shows an "Uploaded files" preview grid (image thumbnails, file cards, capped at 24).

### Audio / image ingestion (Cactus Compute)
- Audio/video uploads and links initially rejected (`format not in {text, document}` → HTTP 400).
- Now: ffmpeg → 16kHz WAV → **Whistle** transcription → transcript chunked as text → fully searchable/answerable.
- Images (uploads + direct links) → **Mirage** description → text chunks.
- Verified live: 23MB archive.org MP3 → transcribed → 9 chunks indexed.

## Open / Known Issues

### Embedding model churn
- **EmbeddingGemma 2 (ONNX q4)**: wired first — text works, 768d, fast batched inference. Audio/video/vision towers downloaded but only audio path was briefly used.
- **Needle 3 (Cactus)**: tried as embedder — **rejected for quality**: "Masroor temple" vs "banana smoothie" cosine was 0.949 vs 0.954 (no separation). It's a tool-routing model, not a retrieval embedder. Also slow: `embed()` is one sequential forward pass per text, no batching → indexing felt very slow (~310% CPU for minutes).
- **RoBERTa (current default)**: `EMBEDDING_BACKEND=roberta` → `sentence-transformers/all-distilroberta-v1` (~82M params). Task prefixes disabled for non-ONNX backends (they're EG2-specific and would corrupt inputs).
- **Migration hazard**: switching `EMBEDDING_BACKEND` changes vector dimension → `_ensure_collection` auto re-embeds the *entire* corpus on the next request. Done twice already (768→3072→768). Corpus was wiped once; re-uploads must settle on one backend.
- `backend/.venv` is a half-finished install (pip killed mid torch download) — backend actually runs on `frontend/.venv`. Harmless but confusing.

### Remaining limitations
- **Whisper/Whistle on music**: the test MP3 was music — transcript is noisy Spanglish/reggaeton phonetics. Fine for speech, poor for sung vocals.
- **No transcription for chat answers about audio timing**: transcript is chunked as plain text; no timestamps in context (Whistle supports `word_timestamps` if needed later).
- **Images inside HTML pages** are stored as URLs and shown in chat, but not Mirage-described (only direct image uploads/links are).
- **EG2 audio-encoder code** (`embed_audio`, `add_audio_chunks`, `embed_audio` in vectorstore) is unused dead code — kept for possible cross-modal retrieval later.
- **Video**: detected and routed to Whistle (audio track only) — no visual content extracted.
- Backend must be **restarted manually** after any backend change; there is no auto-reload.
- First Cactus use downloads model weights (~140MB HF cache) — one-time delay.

### Environment notes
- Frontend: `cd frontend && npm run dev` (Vite, proxies `/api` → localhost:8000).
- Backend: `cd backend && python app.py` using `frontend/.venv` (has torch/qdrant/cactus/etc).
- Cloudflare MCP registered read-only at user scope; 25 Cloudflare skills in `~/.agents/skills/`.
