/** Palette comes from the project brief; surfaces are layered, not boxed. */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#080D18", deep: "#0E1728", panel: "#121E32", line: "#1E2D47",
        cyan: { DEFAULT: "#00D4FF", dim: "#0A8FB0" }, violet: { DEFAULT: "#8B5CF6" },
        ok: "#22C55E", warn: "#F59E0B", bad: "#EF4444", text: "#F1F5F9", mute: "#8EA0BC",
      },
      fontFamily: { sans: ["'Manrope Variable'", "system-ui", "sans-serif"], display: ["'Sora Variable'", "'Manrope Variable'", "sans-serif"] },
      keyframes: {
        sweep: { "0%": { transform: "translateY(0)" }, "100%": { transform: "translateY(100%)" } },
        ringspin: { to: { transform: "rotate(360deg)" } },
        shimmer: { "0%": { backgroundPosition: "-200% 0" }, "100%": { backgroundPosition: "200% 0" } },
      },
      animation: { sweep: "sweep 2.2s ease-in-out infinite alternate", ringspin: "ringspin 18s linear infinite", shimmer: "shimmer 1.6s linear infinite" },
    },
  },
  plugins: [],
};
