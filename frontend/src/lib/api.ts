export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatHit {
  source_id?: string;
  chunk_index?: number;
  text?: string;
  link?: string | null;
  images?: string[];
  [key: string]: unknown;
}

export interface Citation {
  index: number;
  label: string;
  url: string | null;
  kind: "document" | "wikipedia" | "web" | string;
}

export interface ChatResult {
  response: string;
  results: ChatHit[];
  citations?: Citation[];
}

export interface Source {
  id: string;
  type: string | null;
  author_or_collection: string | null;
  coverage: string | null;
  format: string | null;
  source_input_type: string | null;
  source_link: string | null;
  description: string | null;
  nouns: string[];
  image_urls: string[];
  created_at: string | null;
}

export interface Stats {
  total_sources: number;
  by_type: Record<string, number>;
  by_coverage: Record<string, number>;
  sources_with_images: number;
}

export interface SourceRequest {
  type: string;
  author_or_collection?: string;
  coverage?: string;
  format?: string;
  source_input_type: "link" | "text" | "file";
  source_link?: string;
  source_text?: string;
  description?: string;
}

export interface SourceResponse {
  source_id: string;
  status: string;
  chunk_count: number;
  sample_chunks: string[];
}

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const isFormData = options?.body instanceof FormData;
  const res = await fetch(`/api${path}`, {
    headers: isFormData ? undefined : { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}

export const chat = (message: string, history: ChatMessage[]) =>
  api<ChatResult>("/chat", {
    method: "POST",
    body: JSON.stringify({ message, history }),
  });

export const addSource = (payload: SourceRequest) =>
  api<SourceResponse>("/source", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const uploadSourceFile = (
  file: File,
  fields: {
    type: string;
    author_or_collection?: string;
    coverage?: string;
    format?: string;
    description?: string;
  }
) => {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("heritage_type", fields.type);
  if (fields.author_or_collection) fd.append("author_or_collection", fields.author_or_collection);
  if (fields.coverage) fd.append("coverage", fields.coverage);
  if (fields.format) fd.append("source_format", fields.format);
  if (fields.description) fd.append("description", fields.description);
  return api<SourceResponse>("/source/file", { method: "POST", body: fd });
};

export const listSources = () =>
  api<{ sources: Source[] }>("/sources").then((r) => r.sources);

export const getStats = () => api<Stats>("/stats");

export interface SourceFile {
  id: string;
  filename: string;
  mime_type: string | null;
  kind: string | null;
  size_bytes: number;
  source_id: string;
  source_type: string | null;
  source_link: string | null;
  created_at: string | null;
}

export const listFiles = () => api<{ files: SourceFile[] }>("/files").then((r) => r.files);

export const fileRawUrl = (id: string) => `/api/files/${id}/raw`;

export const sendFeedback = (message: string, response: string, rating: "up" | "down") =>
  api<{ status: string }>("/feedback", {
    method: "POST",
    body: JSON.stringify({ message, response, rating }),
  });
