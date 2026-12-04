import type { Layer, Material } from "./content";

const HEIGHT = 58;
const DEPTH = 58;
const STEP = 10;
const SHORTEST = 0.4;
const MIN_WIDTH = 2.5;
const COURSE = 9.7;
const PAD = 4;
const COS30 = Math.cos(Math.PI / 6);

type Point = [number, number];

const base: Record<Material, string> = {
  render: "#ece6db",
  plaster: "#f3efe8",
  eps: "#e1e8f2",
  stone_wool: "#e4c46e",
  glass_wool: "#eed98d",
  wood_fibre: "#c79c6b",
  clay_block: "#cd8566",
  clay_brick: "#bb6e54",
  concrete_block: "#a9b0ba",
  plasterboard: "#ebe8e2",
  air: "#ffffff",
  band: "#5c6470",
};

const masonry = new Set<Material>(["clay_block", "clay_brick", "concrete_block"]);

function shade(hex: string, amount: number) {
  const channel = (i: number) => {
    const value = parseInt(hex.slice(i, i + 2), 16);
    const target = amount > 0 ? 255 : 0;
    return Math.round(value + (target - value) * Math.abs(amount));
  };
  return `rgb(${channel(1)} ${channel(3)} ${channel(5)})`;
}

const project = (x: number, y: number, z: number): Point => [(x - z) * COS30, (x + z) * 0.5 - y];
const path = (points: Point[]) => `M${points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}Z`;
const edge = "rgb(16 24 40 / 0.16)";

/** Every wall in the same frame and at the same size; layers keep their share of the wall's thickness. */
export function WallIllustration({ layers, extent }: { layers: Layer[]; extent: number }) {
  const insideOut = [...layers].reverse();
  const step = Math.min(STEP, (DEPTH * (1 - SHORTEST)) / Math.max(1, insideOut.length - 1));
  const total = insideOut.reduce((sum, layer) => sum + layer.mm, 0);
  const raw = insideOut.map((layer) => Math.max(MIN_WIDTH, (layer.mm / total) * extent));
  const fit = extent / raw.reduce((sum, width) => sum + width, 0);
  let cursor = 0;
  const slabs = insideOut.map((layer, i) => {
    const x0 = cursor;
    const x1 = x0 + raw[i]! * fit;
    cursor = x1;
    return { layer, x0, x1, depth: DEPTH - i * step };
  });
  const corners = [project(0, HEIGHT, 0), project(0, 0, DEPTH), project(extent, 0, DEPTH), project(extent, HEIGHT, 0)];
  const xs = corners.map(([x]) => x);
  const ys = corners.map(([, y]) => y);
  const left = Math.min(...xs) - PAD;
  const top = Math.min(...ys) - PAD;
  const width = Math.max(...xs) - left + PAD;
  const height = Math.max(...ys) - top + PAD + 6;
  const [shadowX, shadowY] = project(cursor / 2, 0, DEPTH / 2);

  return (
    <svg className="x-wall" viewBox={`${left} ${top} ${width} ${height}`} width={width} height={height} aria-hidden="true">
      <ellipse cx={shadowX} cy={shadowY + 4} rx={width * 0.4} ry={7} fill="rgb(16 24 40 / 0.07)" />
      {slabs.map(({ layer, x0, x1, depth }, i) => {
        const colour = base[layer.material];
        const front = [project(x0, 0, depth), project(x1, 0, depth), project(x1, HEIGHT, depth), project(x0, HEIGHT, depth)];
        const face = [project(x1, 0, 0), project(x1, 0, depth), project(x1, HEIGHT, depth), project(x1, HEIGHT, 0)];
        const lid = [project(x0, HEIGHT, 0), project(x1, HEIGHT, 0), project(x1, HEIGHT, depth), project(x0, HEIGHT, depth)];
        return (
          <g key={i}>
            <path d={path(face)} fill={shade(colour, -0.1)} stroke={edge} strokeWidth="0.6" strokeLinejoin="round" />
            <path d={path(front)} fill={shade(colour, -0.02)} stroke={edge} strokeWidth="0.6" strokeLinejoin="round" />
            <path d={path(lid)} fill={shade(colour, 0.38)} stroke={edge} strokeWidth="0.6" strokeLinejoin="round" />
            {masonry.has(layer.material) &&
              Array.from({ length: Math.floor(HEIGHT / COURSE) }, (_, k) => (k + 1) * COURSE).map((y) => {
                const [ax, ay] = project(x0, y, depth);
                const [bx, by] = project(x1, y, depth);
                const [cx, cy] = project(x1, y, 0);
                return (
                  <g key={y} stroke="rgb(255 255 255 / 0.5)" strokeWidth="0.8">
                    <line x1={ax} y1={ay} x2={bx} y2={by} />
                    <line x1={bx} y1={by} x2={cx} y2={cy} />
                  </g>
                );
              })}
          </g>
        );
      })}
    </svg>
  );
}
