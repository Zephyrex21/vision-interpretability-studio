import { useEffect, useRef } from 'react';
import { useTheme } from '../../state/useTheme';
import styles from './NetworkDiagram.module.css';

const LAYERS = [
  { count: 9, radius: 0.53 },
  { count: 13, radius: 0.76 },
  { count: 17, radius: 0.93 },
  { count: 13, radius: 0.72 },
  { count: 7, radius: 0.4 },
];

const EDGES = LAYERS.slice(0, -1).flatMap((layer, index) =>
  Array.from({ length: layer.count }, (_, from) =>
    [0, 1, -1].map((offset) => ({
      layer: index,
      from,
      to:
        (Math.round((from * LAYERS[index + 1].count) / layer.count) +
          offset +
          LAYERS[index + 1].count) %
        LAYERS[index + 1].count,
    })),
  ).flat(),
);

const PALETTES = {
  light: ['#6550e7', '#7857ea', '#8247d5', '#3e6ccc', '#00869d'],
  dark: ['#a18aff', '#b698ff', '#cf83fa', '#81b1ff', '#5fe6e1'],
};

type Point = { x: number; y: number; depth: number };

/** Decorative, procedural signal-flow illustration — not model internals. */
export function NetworkDiagram() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { theme } = useTheme();

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const colors = PALETTES[theme];
    const dark = theme === 'dark';
    let frame = 0;
    let visible = true;
    let width = 0;
    let height = 0;
    let dpr = 1;
    let lastDraw = -Infinity;

    function draw(time: number) {
      if (!ctx || !width || !height) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const scale = Math.min(width, height) * 0.34;
      const rotation = motion.matches ? 0.42 : 0.42 + time * 0.00016;
      const wave = motion.matches ? 2.2 : (time * 0.0011) % 6;
      const positions: Point[][] = [];

      for (let layer = 0; layer < LAYERS.length; layer++) {
        const { count, radius } = LAYERS[layer];
        positions.push(
          Array.from({ length: count }, (_, index) => {
            const angle = (index / count) * Math.PI * 2 + rotation + layer * 0.32;
            const y = Math.sin(angle) * radius;
            const depth = Math.cos(angle) * radius;
            const perspective = 1 + depth * 0.14;
            return {
              x: width * (0.12 + layer * 0.19) + depth * scale * 0.25,
              y: height * 0.5 + y * scale * perspective + depth * scale * 0.12,
              depth,
            };
          }),
        );
      }

      // Delicate orbital scaffolding separates the stages without heavy panels.
      positions.forEach((nodes, layer) => {
        ctx.beginPath();
        nodes.forEach((point, index) => {
          if (index === 0) ctx.moveTo(point.x, point.y);
          else ctx.lineTo(point.x, point.y);
        });
        ctx.closePath();
        ctx.strokeStyle = colors[layer];
        ctx.globalAlpha = dark ? 0.24 : 0.17;
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      for (const edge of EDGES) {
        const a = positions[edge.layer][edge.from];
        const b = positions[edge.layer + 1][edge.to];
        const intensity = Math.max(0, 1 - Math.abs(wave - edge.layer - 0.5));
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = colors[edge.layer];
        ctx.lineWidth = 0.7 + intensity * 0.6;
        ctx.globalAlpha = (dark ? 0.16 : 0.12) + intensity * 0.23;
        ctx.stroke();

        // A small subset of connections carries traveling light packets.
        if ((edge.from + edge.to * 3) % 7 === 0) {
          const progress = wave - edge.layer - (edge.from % 4) * 0.11;
          if (progress >= 0 && progress <= 1) {
            const x = a.x + (b.x - a.x) * progress;
            const y = a.y + (b.y - a.y) * progress;
            ctx.beginPath();
            ctx.arc(x, y, 2.2, 0, Math.PI * 2);
            ctx.globalAlpha = 0.95;
            ctx.fillStyle = colors[edge.layer + 1];
            ctx.shadowColor = colors[edge.layer + 1];
            ctx.shadowBlur = dark ? 12 : 7;
            ctx.fill();
            ctx.shadowBlur = 0;
          }
        }
      }

      positions
        .flatMap((nodes, layer) => nodes.map((point) => ({ point, layer })))
        .sort((a, b) => a.point.depth - b.point.depth)
        .forEach(({ point, layer }) => {
          const activation = Math.max(0, 1 - Math.abs(wave - layer));
          const size = 2.5 + (point.depth + 1) * 0.9 + activation * 0.9;
          ctx.beginPath();
          ctx.arc(point.x, point.y, size + 4, 0, Math.PI * 2);
          ctx.fillStyle = colors[layer];
          ctx.globalAlpha = (dark ? 0.065 : 0.045) + activation * 0.08;
          ctx.fill();
          ctx.beginPath();
          ctx.arc(point.x, point.y, size, 0, Math.PI * 2);
          ctx.globalAlpha = 0.68 + activation * 0.3;
          ctx.shadowColor = colors[layer];
          ctx.shadowBlur = dark ? 9 + activation * 7 : activation * 7;
          ctx.fill();
          ctx.shadowBlur = 0;
        });
      ctx.globalAlpha = 1;
    }

    function tick(time: number) {
      if (time - lastDraw >= 1000 / 30) {
        draw(time);
        lastDraw = time;
      }
      frame = requestAnimationFrame(tick);
    }

    function syncAnimation() {
      cancelAnimationFrame(frame);
      if (visible && !document.hidden && !motion.matches) {
        frame = requestAnimationFrame(tick);
      } else {
        draw(0);
      }
    }

    function resize() {
      if (!canvas) return;
      const bounds = canvas.getBoundingClientRect();
      width = bounds.width;
      height = bounds.height;
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      draw(0);
    }

    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    const intersection = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      syncAnimation();
    });
    intersection.observe(canvas);
    motion.addEventListener('change', syncAnimation);
    document.addEventListener('visibilitychange', syncAnimation);
    resize();
    syncAnimation();

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      intersection.disconnect();
      motion.removeEventListener('change', syncAnimation);
      document.removeEventListener('visibilitychange', syncAnimation);
    };
  }, [theme]);

  return (
    <div className={styles.scene} data-testid="neural-network-visual">
      <div className={styles.grid} aria-hidden="true" />
      <canvas ref={canvasRef} className={styles.canvas} aria-hidden="true" />
      <div className={styles.caption}>
        <span>Input</span>
        <span>Feature layers</span>
        <span>Prediction</span>
      </div>
      <p className={styles.note}>Illustrative neural signal flow</p>
    </div>
  );
}
