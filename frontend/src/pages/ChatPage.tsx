import { FormEvent, useEffect, useRef, useState } from "react";
import { ArrowUp, Check, Copy, Mic, ThumbsDown, ThumbsUp, Volume2 } from "lucide-react";
import { FlipText } from "@/components/block/flip-text";
import { DraggableMarquee } from "@/components/block/draggable-marquee";
import { chat, ChatHit, ChatMessage, Citation, sendFeedback } from "@/lib/api";
import { renderRichText } from "@/lib/richtext";

type UiMessage = ChatMessage & { results?: ChatHit[]; citations?: Citation[] };

interface SpeechRecognitionResultList {
  [index: number]: { transcript: string };
}
interface SpeechRecognitionEventLike {
  results: { [index: number]: SpeechRecognitionResultList };
}
interface SpeechRecognitionLike {
  lang: string;
  interimResults: boolean;
  onresult: ((e: SpeechRecognitionEventLike) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
  start: () => void;
  stop: () => void;
}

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

const marqueeItems = HERITAGE_TYPES.map((t, i) => ({ id: i, src: "", label: t }));

export default function ChatPage() {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [speakingIdx, setSpeakingIdx] = useState<number | null>(null);
  const [ratings, setRatings] = useState<Record<number, "up" | "down">>({});
  const [listening, setListening] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const recognitionRef = useRef<{ stop: () => void } | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (!text || loading) return;
    const next: UiMessage[] = [...messages, { role: "user", content: text }];
    setMessages(next);
    setInput("");
    setLoading(true);
    try {
      const res = await chat(text, messages);
      setMessages([
        ...next,
        {
          role: "assistant",
          content: res.response,
          results: res.results,
          citations: res.citations,
        },
      ]);
    } catch (err) {
      setMessages([
        ...next,
        { role: "assistant", content: `Error: ${err instanceof Error ? err.message : String(err)}` },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function copyMessage(i: number, content: string) {
    navigator.clipboard.writeText(content).then(() => {
      setCopiedIdx(i);
      setTimeout(() => setCopiedIdx((c) => (c === i ? null : c)), 1500);
    });
  }

  function speakMessage(i: number, content: string) {
    if (speakingIdx === i) {
      speechSynthesis.cancel();
      setSpeakingIdx(null);
      return;
    }
    speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(content);
    utterance.onend = () => setSpeakingIdx((s) => (s === i ? null : s));
    utterance.onerror = () => setSpeakingIdx((s) => (s === i ? null : s));
    speechSynthesis.speak(utterance);
    setSpeakingIdx(i);
  }

  async function rateMessage(i: number, rating: "up" | "down") {
    const userMsg = [...messages.slice(0, i)].reverse().find((m) => m.role === "user");
    const botMsg = messages[i];
    if (!botMsg) return;
    setRatings((r) => ({ ...r, [i]: rating }));
    try {
      await sendFeedback(userMsg?.content ?? "", botMsg.content, rating);
    } catch {
      /* keep the visual rating even if storage fails */
    }
  }

  function toggleMic() {
    const w = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionLike;
    };
    const SR = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (!SR) {
      setInput((v) => v + " [speech recognition not supported in this browser]");
      return;
    }
    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
      return;
    }
    const rec = new SR();
    recognitionRef.current = rec;
    rec.lang = "en-US";
    rec.interimResults = false;
    rec.onresult = (e) => {
      const text = e.results[0][0].transcript as string;
      setInput((v) => (v ? `${v} ${text}` : text));
    };
    rec.onend = () => setListening(false);
    rec.onerror = () => setListening(false);
    rec.start();
    setListening(true);
  }

  return (
    <div className="space-y-6">
      <section className="flex flex-col items-center gap-3 px-6 py-12 text-center">
        <div className="rounded-3xl border border-white/10 bg-white/[0.04] px-8 py-6 shadow-2xl shadow-black/40">
          <FlipText className="text-4xl font-bold tracking-tight text-white drop-shadow-[0_0_30px_rgba(56,189,248,0.35)] sm:text-5xl">
            Himachal Pradesh Heritage
          </FlipText>
        </div>
        <p className="max-w-xl text-sm text-neutral-300">
          Ask anything about the state's architectural, intangible, linguistic and
          community heritage — answered from the uploaded corpus.
        </p>
      </section>

      <DraggableMarquee
        items={marqueeItems}
        speed={0.6}
        pauseOnHover
        label="Heritage types"
        renderItem={(item) => (
          <span className="mx-2 inline-block rounded-full border border-neutral-700 bg-neutral-900 px-4 py-1.5 text-sm text-neutral-300">
            {String(item.label ?? "")}
          </span>
        )}
      />

      <section className="rounded-2xl border border-neutral-800 bg-neutral-900/60">
        <div className="max-h-[55vh] space-y-4 overflow-y-auto p-5">
          {messages.length === 0 && (
            <p className="text-sm text-neutral-500">
              No messages yet — ask about a fort, temple, festival or tradition.
            </p>
          )}
          {messages.map((m, i) => (
            <div
              key={i}
              className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
            >
              <div
                className={`max-w-[85%] rounded-xl px-4 py-2.5 text-sm leading-relaxed ${
                  m.role === "user"
                    ? "whitespace-pre-wrap bg-sky-700 text-white"
                    : "border border-neutral-700 bg-neutral-800 text-neutral-100"
                }`}
              >
                {m.role === "user" ? m.content : renderRichText(m.content, m.citations)}
                {m.role === "assistant" && (
                  <div className="mt-2 flex items-center gap-1 border-t border-neutral-700/60 pt-2">
                    <button
                      type="button"
                      onClick={() => copyMessage(i, m.content)}
                      className="rounded-md p-1.5 text-neutral-400 transition-colors hover:bg-neutral-700/60 hover:text-white"
                      title="Copy answer"
                      aria-label="Copy answer"
                    >
                      {copiedIdx === i ? <Check size={14} /> : <Copy size={14} />}
                    </button>
                    <button
                      type="button"
                      onClick={() => speakMessage(i, m.content)}
                      className={`rounded-md p-1.5 transition-colors hover:bg-neutral-700/60 ${
                        speakingIdx === i ? "text-sky-400" : "text-neutral-400 hover:text-white"
                      }`}
                      title={speakingIdx === i ? "Stop reading" : "Read aloud"}
                      aria-label="Read aloud"
                    >
                      <Volume2 size={14} />
                    </button>
                    <button
                      type="button"
                      onClick={() => rateMessage(i, "up")}
                      className={`rounded-md p-1.5 transition-colors hover:bg-neutral-700/60 ${
                        ratings[i] === "up" ? "text-emerald-400" : "text-neutral-400 hover:text-white"
                      }`}
                      title="Good answer"
                      aria-label="Good answer"
                    >
                      <ThumbsUp size={14} />
                    </button>
                    <button
                      type="button"
                      onClick={() => rateMessage(i, "down")}
                      className={`rounded-md p-1.5 transition-colors hover:bg-neutral-700/60 ${
                        ratings[i] === "down" ? "text-rose-400" : "text-neutral-400 hover:text-white"
                      }`}
                      title="Bad answer"
                      aria-label="Bad answer"
                    >
                      <ThumbsDown size={14} />
                    </button>
                  </div>
                )}
              </div>
            </div>
          ))}
          {loading && (
            <div className="flex justify-start">
              <div className="rounded-xl border border-neutral-700 bg-neutral-800 px-4 py-2.5 text-sm text-neutral-400">
                Searching the archive…
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        <form onSubmit={onSubmit} className="composer-shell m-3">
          <div className="flex items-center gap-1.5 px-1">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about Himachal heritage…"
              className="composer-input"
            />
            <span className="keycap hidden sm:inline-grid" title="Press Enter to send">↵</span>
            <button
              type="button"
              onClick={toggleMic}
              className={`composer-icon-btn ${listening ? "text-rose-400" : ""}`}
              title={listening ? "Stop listening" : "Voice input"}
              aria-label="Voice input"
            >
              <Mic size={16} strokeWidth={1.8} />
            </button>
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="composer-send"
              aria-label="Send message"
            >
              <ArrowUp size={17} strokeWidth={2.4} />
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
