import { FormEvent, useState } from "react";
import { addSource, SourceRequest, SourceResponse, uploadSourceFile } from "@/lib/api";

const HERITAGE_TYPES = [
  "Architectural heritage",
  "Intangible heritage",
  "Historical records",
  "Art and handicrafts",
  "Linguistic heritage",
  "Geospatial data",
  "Visual heritage",
  "Audio and video",
  "Academic literature",
  "Community knowledge",
];

const COVERAGE = [
  "Bilaspur", "Chamba", "Hamirpur", "Kangra", "Kinnaur", "Kullu",
  "Lahaul and Spiti", "Mandi", "Shimla", "Sirmaur", "Solan", "Una",
  "Statewide", "Upper", "Western", "Trans",
];

const FORMATS = ["image", "hyperlink", "text", "audio", "video"];

export default function UploadPage() {
  const [form, setForm] = useState({
    type: "",
    author_or_collection: "",
    coverage: "",
    format: "",
    source_input_type: "link" as "link" | "text" | "file",
    source_link: "",
    source_text: "",
    description: "",
  });
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<SourceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const set = (k: keyof typeof form) => (e: { target: { value: string } }) =>
    setForm((f) => ({ ...f, [k]: e.target.value }));

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      if (form.source_input_type === "file") {
        if (!file) {
          setError("Please choose a file to upload.");
          setBusy(false);
          return;
        }
        setResult(
          await uploadSourceFile(file, {
            type: form.type,
            author_or_collection: form.author_or_collection || undefined,
            coverage: form.coverage || undefined,
            format: form.format || undefined,
            description: form.description || undefined,
          })
        );
      } else {
        const payload: SourceRequest = {
          type: form.type,
          author_or_collection: form.author_or_collection || undefined,
          coverage: form.coverage || undefined,
          format: form.format || undefined,
          source_input_type: form.source_input_type,
          source_link: form.source_link || undefined,
          source_text: form.source_text || undefined,
          description: form.description || undefined,
        };
        setResult(await addSource(payload));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-neutral-100">Add a heritage source</h1>
        <p className="mt-1 text-sm text-neutral-500">
          Provide a link or paste text. Content is chunked, embedded and indexed for chat.
        </p>
      </div>

      <form onSubmit={onSubmit} className="field-shell space-y-5">
        <div className="grid gap-5 sm:grid-cols-2">
          <div>
            <label className="field-label">Type</label>
            <select value={form.type} onChange={set("type")} required className="field-select">
              <option value="">Select…</option>
              {HERITAGE_TYPES.map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label">Coverage</label>
            <select value={form.coverage} onChange={set("coverage")} className="field-select">
              <option value="">Select…</option>
              {COVERAGE.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label">Author / collection</label>
            <input value={form.author_or_collection} onChange={set("author_or_collection")} className="field-input" placeholder="e.g. ASI survey, local archive" />
          </div>
          <div>
            <label className="field-label">Format</label>
            <select value={form.format} onChange={set("format")} className="field-select">
              <option value="">Select…</option>
              {FORMATS.map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="field-label">Source input</label>
          <div className="flex gap-5 pt-1">
            {(["link", "text", "file"] as const).map((v) => (
              <label key={v} className="field-radio">
                <input
                  type="radio"
                  name="source_input_type"
                  checked={form.source_input_type === v}
                  onChange={() => setForm((f) => ({ ...f, source_input_type: v }))}
                />
                {v === "link" ? "Link" : v === "text" ? "Text" : "File"}
              </label>
            ))}
          </div>
        </div>

        {form.source_input_type === "link" ? (
          <div>
            <label className="field-label">Source link</label>
            <input value={form.source_link} onChange={set("source_link")} required className="field-input" placeholder="https://…" />
          </div>
        ) : form.source_input_type === "text" ? (
          <div>
            <label className="field-label">Source text</label>
            <textarea value={form.source_text} onChange={set("source_text")} required rows={8} className="field-textarea" placeholder="Paste the source content…" />
          </div>
        ) : (
          <div>
            <label className="field-label">Source file</label>
            <input
              type="file"
              required
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="block w-full text-sm text-neutral-300 file:mr-4 file:rounded-lg file:border-0 file:bg-neutral-700 file:px-4 file:py-2 file:text-sm file:text-white hover:file:bg-neutral-600"
            />
            <p className="mt-1 text-xs text-neutral-500">
              PDF, Word, Excel, PowerPoint, HTML, Markdown, images metadata and plain text are auto-detected.
            </p>
          </div>
        )}

        <div>
          <label className="field-label">Description</label>
          <textarea value={form.description} onChange={set("description")} rows={3} className="field-textarea" placeholder="Short summary of what this source covers…" />
        </div>

        <div className="pt-1">
          <button type="submit" disabled={busy} className="metal-btn">
            {busy ? "Indexing…" : "Add source"}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-2xl border border-white/10 bg-gradient-to-b from-[#1c1c1c] to-[#121212] px-4 py-3 text-sm text-neutral-300 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]">
          {error}
        </div>
      )}

      {result && (
        <div className="space-y-3 rounded-2xl border border-white/10 bg-gradient-to-b from-[#1c1c1c] to-[#121212] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]">
          <p className="text-sm text-neutral-300">
            Stored <span className="font-mono text-neutral-400">{result.source_id}</span> —{" "}
            <strong className="text-neutral-100">{result.chunk_count}</strong> chunks indexed.
          </p>
          {result.sample_chunks.length > 0 && (
            <details className="text-sm">
              <summary className="cursor-pointer text-neutral-500 transition-colors hover:text-neutral-200">
                Show {result.sample_chunks.length} sample chunks
              </summary>
              <div className="mt-3 space-y-3">
                {result.sample_chunks.map((c, i) => (
                  <pre key={i} className="max-h-48 overflow-auto whitespace-pre-wrap rounded-xl border border-white/[0.07] bg-black/60 p-3 text-xs text-neutral-400 shadow-[inset_0_1px_3px_rgba(0,0,0,0.6)]">
                    {c}
                  </pre>
                ))}
              </div>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
