const STARS = Array.from({ length: 48 }, (_, i) => ({
  id: i,
  left: `${(i * 37.7 + 13) % 100}%`,
  top: `${(i * 53.3 + 7) % 55}%`,
  size: i % 5 === 0 ? 2.5 : i % 3 === 0 ? 1.8 : 1.2,
  delay: `${(i % 7) * 0.6}s`,
  duration: `${2.4 + (i % 4) * 0.8}s`,
}));

/** Fixed full-viewport animated Himalayan night scene used as the app background. */
export default function HimalayanBackdrop() {
  return (
    <div className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-[#060a18]">
      {/* sky */}
      <div className="absolute inset-0 bg-gradient-to-b from-[#05081a] via-[#0d1830] to-[#1c2c4d]" />

      {/* stars */}
      {STARS.map((s) => (
        <span
          key={s.id}
          className="him-star absolute rounded-full bg-white"
          style={{
            left: s.left,
            top: s.top,
            width: s.size,
            height: s.size,
            animationDelay: s.delay,
            animationDuration: s.duration,
          }}
        />
      ))}

      {/* moon */}
      <div className="absolute right-[12%] top-[10%] h-16 w-16 rounded-full bg-gradient-to-br from-neutral-100 to-neutral-300 opacity-80 shadow-[0_0_60px_20px_rgba(226,232,240,0.15)] sm:h-20 sm:w-20" />

      {/* mountain layers */}
      <svg
        className="absolute bottom-0 left-0 h-[55vh] min-h-[280px] w-full"
        viewBox="0 0 1440 320"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {/* far range — hazy */}
        <path
          d="M0,220 L120,140 L240,200 L360,90 L480,180 L620,110 L760,190 L900,80 L1040,170 L1180,100 L1320,180 L1440,130 L1440,320 L0,320 Z"
          fill="#22344f"
          opacity="0.55"
        />
        {/* mid range */}
        <path
          d="M0,260 L160,170 L320,240 L520,140 L700,230 L880,150 L1060,230 L1240,160 L1440,240 L1440,320 L0,320 Z"
          fill="#16233a"
          opacity="0.8"
        />
        {/* near range with snow caps */}
        <path
          d="M0,300 L200,210 L380,280 L560,190 L760,270 L980,200 L1200,280 L1440,220 L1440,320 L0,320 Z"
          fill="#0b1424"
        />
        {/* snow caps */}
        <path d="M352,102 L360,90 L372,101 L366,97 L360,103 L354,97 Z" fill="#dbe7f3" opacity="0.85" />
        <path d="M892,94 L900,80 L912,93 L906,89 L900,95 L894,89 Z" fill="#dbe7f3" opacity="0.85" />
        <path d="M552,204 L560,190 L572,203 L566,199 L560,205 L554,199 Z" fill="#dbe7f3" opacity="0.8" />
        <path d="M972,214 L980,200 L992,213 L986,209 L980,215 L974,209 Z" fill="#dbe7f3" opacity="0.8" />
      </svg>

      {/* drifting mist bands */}
      <div className="him-mist absolute bottom-[30vh] left-[-10%] h-24 w-[120%] bg-gradient-to-r from-transparent via-white/[0.06] to-transparent blur-2xl" />
      <div
        className="him-mist absolute bottom-[18vh] left-[-10%] h-32 w-[120%] bg-gradient-to-r from-transparent via-white/[0.05] to-transparent blur-3xl"
        style={{ animationDelay: "-9s", animationDuration: "24s" }}
      />
      <div
        className="him-mist absolute bottom-0 left-[-10%] h-40 w-[120%] bg-gradient-to-t from-[#0b1424]/80 via-transparent to-transparent blur-2xl"
        style={{ animationDelay: "-4s", animationDuration: "30s" }}
      />
    </div>
  );
}
