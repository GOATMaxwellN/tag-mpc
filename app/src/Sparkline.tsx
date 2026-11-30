import { useEffect, useRef } from "react";

/** Distance-vs-time over the last 30 s, with the capture threshold as a guide line. */
export function Sparkline({ history, threshold }: {
  history: React.MutableRefObject<{ t: number; d: number }[]>;
  threshold: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const thr = useRef(threshold);
  thr.current = threshold;

  useEffect(() => {
    const c = ref.current!;
    const ctx = c.getContext("2d")!;
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth, h = c.clientHeight;
      if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const hs = history.current;
      if (hs.length < 2) return;
      const t1 = hs[hs.length - 1].t, t0 = t1 - 30;
      const dMax = Math.max(4, ...hs.map((p) => p.d));
      const X = (t: number) => ((t - t0) / 30) * w;
      const Y = (d: number) => h - 4 - (d / dMax) * (h - 8);
      ctx.strokeStyle = "rgba(255,255,255,0.18)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(0, Y(thr.current)); ctx.lineTo(w, Y(thr.current)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#b9c2d8";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      hs.forEach((p, i) => (i ? ctx.lineTo(X(p.t), Y(p.d)) : ctx.moveTo(X(p.t), Y(p.d))));
      ctx.stroke();
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [history]);

  return <canvas ref={ref} className="spark" />;
}
