import { ReactNode } from "react";
import type { Citation } from "./api";

const BOLD_RE = /\*\*([^*]+)\*\*/g;
const CITE_RE = /\[(\d+)\]/g;
const PAREN_LINK_RE = /\((\d+)\)\s+(https?:\/\/[^\s)]+)/g;
const IMG_RE = /!\[([^\]]*)\]\([^)\s]+\)/g;
const SOURCE_LINE_RE = /^\((\d+)\)\s+(.*)$/;
const URL_AT_END_RE = /(https?:\/\/\S+)\s*$/;

function linkMapFor(citations: Citation[] | undefined): Record<number, string> {
  const map: Record<number, string> = {};
  for (const c of citations ?? []) {
    if (c.url) map[c.index] = c.url;
  }
  return map;
}

/** Inline formatting: **bold**, [i] citations → hyperlinks, (i) url fallback links. */
function renderInline(
  text: string,
  links: Record<number, string>,
  keyPrefix: string
): ReactNode[] {
  const nodes: ReactNode[] = [];
  const re = new RegExp(`${BOLD_RE.source}|${CITE_RE.source}|${PAREN_LINK_RE.source}`, "g");
  let last = 0;
  let key = 0;
  for (const m of text.matchAll(re)) {
    const idx = m.index ?? 0;
    if (idx > last) nodes.push(text.slice(last, idx));
    const k = `${keyPrefix}-${key++}`;
    if (m[1] !== undefined) {
      // **bold**
      nodes.push(<strong key={k} className="font-semibold text-white">{m[1]}</strong>);
    } else if (m[2] !== undefined) {
      // [i] citation
      const n = Number(m[2]);
      const href = links[n];
      nodes.push(
        href ? (
          <a
            key={k}
            href={href}
            target="_blank"
            rel="noreferrer"
            className="mx-0.5 align-super text-xs font-medium text-sky-400 hover:text-sky-300 hover:underline"
          >
            [{n}]
          </a>
        ) : (
          <span key={k} className="mx-0.5 align-super text-xs text-neutral-500">[{n}]</span>
        )
      );
    } else if (m[3] !== undefined) {
      // (i) https://… fallback citation
      nodes.push(
        <a key={k} href={m[4]} target="_blank" rel="noreferrer" className="text-sky-400 hover:underline">
          ({m[3]}) {m[4]}
        </a>
      );
    }
    last = idx + m[0].length;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}

function renderSourcesBlock(block: string): ReactNode {
  const items: { i: string; label: string; url: string | null; kind: string }[] = [];
  for (const line of block.split("\n")) {
    const m = line.trim().match(SOURCE_LINE_RE);
    if (!m) continue;
    let rest = m[2].trim();
    let url: string | null = null;
    const urlMatch = rest.match(URL_AT_END_RE);
    if (urlMatch) {
      url = urlMatch[1];
      rest = rest.slice(0, urlMatch.index).replace(/\s*[—–-]\s*$/, "").trim();
    }
    const kindMatch = rest.match(/^\[(Wikipedia|Web)\]\s+(.*)$/i);
    const kind = kindMatch ? kindMatch[1].toLowerCase() : "document";
    const label = kindMatch ? kindMatch[2] : rest;
    items.push({ i: m[1], label: label || url || "source", url, kind });
  }
  if (!items.length) return null;
  return (
    <div className="mt-4 border-t border-neutral-700 pt-3">
      <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-neutral-500">Sources</p>
      <ol className="space-y-1">
        {items.map(({ i, label, url, kind }, idx) => (
          <li key={`${i}-${idx}`} className="text-sm">
            {kind !== "document" && (
              <span className="mr-1.5 rounded bg-neutral-700/60 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-neutral-400">
                {kind}
              </span>
            )}
            {url ? (
              <a
                href={url}
                target="_blank"
                rel="noreferrer"
                className="break-all text-sky-400 hover:underline"
              >
                ({i}) {label} — {url}
              </a>
            ) : (
              <span className="text-neutral-300">
                ({i}) {label}
              </span>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}

function renderImagesBlock(block: string): ReactNode {
  const urls: string[] = [];
  for (const m of block.matchAll(IMG_RE)) {
    if (m[2] && !urls.includes(m[2])) urls.push(m[2]);
  }
  if (!urls.length) return null;
  return (
    <div className="mt-4">
      <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-neutral-500">Images</p>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        {urls.map((url, i) => (
          <a key={url} href={url} target="_blank" rel="noreferrer">
            <img
              src={url}
              alt={`source image ${i + 1}`}
              className="h-36 w-full rounded-lg border border-neutral-700 object-cover transition-opacity hover:opacity-80"
              loading="lazy"
            />
          </a>
        ))}
      </div>
    </div>
  );
}

/** Renders a backend chat response: markdown-lite body + Sources links + Images grid. */
export function renderRichText(text: string, citations?: Citation[]): ReactNode {
  const links = linkMapFor(citations);
  const sourcesIdx = text.search(/\n\nSources:\n/);
  const imagesIdx = text.search(/\n\nImages:\n/);

  let body = text;
  let sourcesBlock: string | null = null;
  let imagesBlock: string | null = null;

  if (sourcesIdx !== -1 || imagesIdx !== -1) {
    const cuts = [sourcesIdx, imagesIdx].filter((i) => i !== -1).sort((a, b) => a - b);
    const first = cuts[0];
    body = text.slice(0, first);
    if (sourcesIdx !== -1) {
      const end = imagesIdx !== -1 && imagesIdx > sourcesIdx ? imagesIdx : text.length;
      sourcesBlock = text.slice(sourcesIdx + "\n\nSources:\n".length, end);
    }
    if (imagesIdx !== -1) {
      imagesBlock = text.slice(imagesIdx + "\n\nImages:\n".length);
    }
  }

  const bodyNodes = body
    .split(/\n{2,}/)
    .map((para, i) => (
      <p key={i} className="whitespace-pre-wrap leading-relaxed">
        {renderInline(para, links, `p${i}`)}
      </p>
    ));

  return (
    <div>
      <div className="space-y-3">{bodyNodes}</div>
      {sourcesBlock && renderSourcesBlock(sourcesBlock)}
      {imagesBlock && renderImagesBlock(imagesBlock)}
    </div>
  );
}
