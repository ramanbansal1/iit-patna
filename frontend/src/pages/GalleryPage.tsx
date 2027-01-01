import { useEffect, useState } from "react";
import { FileText } from "lucide-react";
import { HoverImg } from "@/components/block/hover-img";
import { ParallaxSlider, ParallaxSlide } from "@/components/block/parallax-slider";
import { fileRawUrl, listFiles, listSources, Source, SourceFile } from "@/lib/api";

const MAX_FILE_PREVIEWS = 24;

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export default function GalleryPage() {
  const [sources, setSources] = useState<Source[] | null>(null);
  const [files, setFiles] = useState<SourceFile[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listSources()
      .then(setSources)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
    listFiles()
      .then(setFiles)
      .catch(() => setFiles([]));
  }, []);

  const withImages = (sources ?? []).filter((s) => s.image_urls?.length);
  const slides: ParallaxSlide[] = withImages.slice(0, 8).map((s) => ({
    title: s.author_or_collection || s.type || "Heritage source",
    image: s.image_urls[0],
    alt: s.description || s.type || "Heritage image",
  }));
  const projects = withImages.map((s) => ({
    title: s.author_or_collection || s.type || "Untitled",
    label: [s.type, s.coverage].filter(Boolean).join(" · ") || "Heritage source",
    imageSrc: s.image_urls[0],
  }));

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Heritage gallery</h1>
        <p className="mt-1 text-sm text-neutral-400">
          Images extracted from uploaded sources.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-800 bg-red-950/50 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}
      {sources === null && !error && (
        <p className="text-sm text-neutral-500">Loading sources…</p>
      )}
      {sources !== null && sources.length === 0 && (
        <p className="text-sm text-neutral-500">No sources yet — add one on the Upload page.</p>
      )}

      {slides.length > 0 && (
        <ParallaxSlider
          slides={slides}
          orientation="landscape"
          eyebrow="Himachal Pradesh"
          title="Heritage in pictures"
          description="Drag to browse imagery pulled from the archive."
          label="Heritage gallery"
        />
      )}

      {projects.length > 0 && (
        <section>
          <h2 className="mb-4 text-lg font-medium text-neutral-200">Sources with images</h2>
          <HoverImg projects={projects} isContained />
        </section>
      )}

      {files.length > 0 && (
        <section>
          <h2 className="mb-4 text-lg font-medium text-neutral-200">Uploaded files</h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {files.slice(0, MAX_FILE_PREVIEWS).map((f) => (
              <a
                key={f.id}
                href={fileRawUrl(f.id)}
                target="_blank"
                rel="noreferrer"
                className="group overflow-hidden rounded-xl border border-neutral-800 bg-neutral-900/60 transition-colors hover:border-sky-700"
              >
                {f.kind === "image" ? (
                  <img
                    src={fileRawUrl(f.id)}
                    alt={f.filename}
                    className="h-40 w-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="flex h-40 w-full flex-col items-center justify-center gap-2 bg-neutral-800 text-neutral-400">
                    <FileText size={28} strokeWidth={1.5} />
                    <span className="text-xs uppercase tracking-wide">{f.kind || "file"}</span>
                  </div>
                )}
                <div className="p-3">
                  <p className="truncate text-sm font-medium text-neutral-100 group-hover:text-sky-300" title={f.filename}>
                    {f.filename}
                  </p>
                  <p className="mt-0.5 text-xs text-neutral-500">
                    {f.mime_type || "unknown"} · {formatSize(f.size_bytes)}
                  </p>
                </div>
              </a>
            ))}
          </div>
          {files.length > MAX_FILE_PREVIEWS && (
            <p className="mt-3 text-xs text-neutral-500">
              Showing {MAX_FILE_PREVIEWS} of {files.length} files.
            </p>
          )}
        </section>
      )}

      {sources && sources.length > 0 && (
        <section>
          <h2 className="mb-4 text-lg font-medium text-neutral-200">All sources</h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {sources.map((s) => (
              <a
                key={s.id}
                href={s.source_link || "#"}
                target="_blank"
                rel="noreferrer"
                className="group overflow-hidden rounded-xl border border-neutral-800 bg-neutral-900/60 transition-colors hover:border-sky-700"
              >
                {s.image_urls?.[0] ? (
                  <img
                    src={s.image_urls[0]}
                    alt={s.description || s.type || ""}
                    className="h-40 w-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="flex h-40 w-full items-center justify-center bg-neutral-800 text-xs text-neutral-500">
                    No image
                  </div>
                )}
                <div className="p-4">
                  <div className="flex flex-wrap gap-2 text-xs">
                    {s.type && (
                      <span className="rounded-full bg-sky-900/60 px-2 py-0.5 text-sky-300">{s.type}</span>
                    )}
                    {s.coverage && (
                      <span className="rounded-full bg-neutral-800 px-2 py-0.5 text-neutral-300">{s.coverage}</span>
                    )}
                  </div>
                  <p className="mt-2 text-sm font-medium text-neutral-100 group-hover:text-sky-300">
                    {s.author_or_collection || s.description || "Untitled source"}
                  </p>
                  {s.description && (
                    <p className="mt-1 line-clamp-2 text-xs text-neutral-500">{s.description}</p>
                  )}
                </div>
              </a>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
