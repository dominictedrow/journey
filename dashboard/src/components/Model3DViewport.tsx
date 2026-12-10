import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { Model3DItem, Point3D } from "../types";

interface Model3DViewportProps {
  model: Model3DItem;
  expanded?: boolean;
}

// ---------------------------------------------------------------------------
// Color helpers
// ---------------------------------------------------------------------------

const COLOR_RED = new THREE.Color("#EF4444");
const COLOR_AMBER = new THREE.Color("#F59E0B");
const COLOR_CYAN = new THREE.Color("#06B6D4");
const COLOR_GREEN = new THREE.Color("#22C55E");
const COLOR_BLUE = new THREE.Color("#3B82F6");
const COLOR_SLATE = new THREE.Color("#1E3A5F");

function clamp(v: number, lo: number, hi: number): number {
  const n = Number.isFinite(v) ? v : 0;
  return Math.max(lo, Math.min(hi, n));
}

function hasValidSurface(surface: number[][] | undefined): surface is number[][] {
  return Boolean(surface && surface.length > 1 && Array.isArray(surface[0]) && surface[0].length > 1);
}

/** Map [0, 1] -> red -> amber -> green (or cyan -> green) */
function colorFromUnit(t: number, mode: "rg" | "cga" | "prob" = "rg"): THREE.Color {
  const u = clamp(t, 0, 1);
  const c = new THREE.Color();
  if (mode === "rg") {
    if (u < 0.5) {
      c.lerpColors(COLOR_RED, COLOR_AMBER, u * 2);
    } else {
      c.lerpColors(COLOR_AMBER, COLOR_GREEN, (u - 0.5) * 2);
    }
    return c;
  }
  if (mode === "cga") {
    if (u < 0.55) {
      c.lerpColors(COLOR_CYAN, COLOR_GREEN, u / 0.55);
    } else {
      c.lerpColors(COLOR_GREEN, COLOR_AMBER, (u - 0.55) / 0.45);
    }
    return c;
  }
  // prob
  if (u < 0.5) {
    c.lerpColors(COLOR_BLUE, COLOR_CYAN, u * 2);
  } else {
    c.lerpColors(COLOR_CYAN, COLOR_GREEN, (u - 0.5) * 2);
  }
  return c;
}

/** Map [-1, 1] -> red -> cyan -> green */
function colorFromSigned(v: number): THREE.Color {
  const u = clamp(v, -1, 1);
  const c = new THREE.Color();
  if (u < 0) {
    c.lerpColors(COLOR_CYAN, COLOR_RED, -u);
  } else {
    c.lerpColors(COLOR_CYAN, COLOR_GREEN, u);
  }
  return c;
}

// ---------------------------------------------------------------------------
// Deterministic fallback generators (so no viewport ever looks dead/blank)
// ---------------------------------------------------------------------------

function hashSeed(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

function makePrng(seedStr: string): () => number {
  let state = Math.floor(hashSeed(seedStr) * 0x7fffffff) || 1337;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function fallbackSurface(rows: number, cols: number, seed: number, amp: number): number[][] {
  const grid: number[][] = [];
  for (let i = 0; i < rows; i++) {
    const row: number[] = [];
    for (let j = 0; j < cols; j++) {
      const x = (i / Math.max(rows - 1, 1)) * 2 - 1;
      const y = (j / Math.max(cols - 1, 1)) * 2 - 1;
      const z =
        amp *
        (0.5 * Math.sin(2.3 * x + seed) * Math.cos(2.0 * y - seed * 0.4) +
          0.25 * Math.exp(-((x - 0.2) ** 2 + (y + 0.15) ** 2) * 3.0));
      row.push(z);
    }
    grid.push(row);
  }
  return grid;
}

function fallbackPoints(model: Model3DItem): Point3D[] {
  const rand = makePrng(model.id + ":" + model.kind);
  const pts: Point3D[] = [];

  switch (model.kind) {
    case "scatter_plane": {
      for (let i = 0; i < 48; i++) {
        const x = rand() * 1.8 - 0.9;
        const z = rand() * 1.8 - 0.9;
        const planeY = 0.22 * x - 0.15 * z;
        const side = i % 2 === 0 ? 1 : -1;
        const y = clamp(planeY + side * (0.18 + rand() * 0.65), -0.95, 0.95);
        const val = clamp((y + 1) / 2, 0.05, 0.95);
        pts.push({ x, y, z, val, label: `sample_${i}` });
      }
      return pts;
    }
    case "constellation": {
      const clusters: [number, number, number, number][] = [
        [-0.55, 0.35, -0.5, -0.65],
        [0.55, 0.45, -0.15, 0.72],
        [0.1, -0.25, 0.55, 0.15],
        [-0.35, 0.1, 0.45, -0.2],
      ];
      for (let i = 0; i < 36; i++) {
        const c = clusters[i % clusters.length];
        const x = clamp(c[0] + (rand() - 0.5) * 0.55, -0.95, 0.95);
        const y = clamp(c[1] + (rand() - 0.5) * 0.55, -0.95, 0.95);
        const z = clamp(c[2] + (rand() - 0.5) * 0.55, -0.95, 0.95);
        const val = clamp(c[3] + (rand() - 0.5) * 0.4, -1, 1);
        pts.push({ x, y, z, val, label: `node_${i}` });
      }
      return pts;
    }
    case "surface_points": {
      for (let i = 0; i < 42; i++) {
        const x = rand() * 1.8 - 0.9;
        const z = rand() * 1.8 - 0.9;
        const y = clamp(
          0.45 * Math.sin(2.2 * x + 1.1) * Math.cos(2.0 * z - 0.5) + (rand() - 0.5) * 0.25,
          -0.9,
          0.9,
        );
        pts.push({ x, y, z, val: y, label: `mlp_${i}` });
      }
      return pts;
    }
    case "ribbon": {
      for (let i = 0; i < 44; i++) {
        const t = i / 43;
        const x = t * 1.9 - 0.95;
        const y = 0.52 * Math.sin(t * Math.PI * 3.5) * Math.cos(t * Math.PI * 1.2) + 0.12 * Math.sin(t * 11);
        const z = 0.45 * Math.cos(t * Math.PI * 2.4);
        pts.push({ x, y, z, val: clamp((y + 1) / 2, 0, 1), label: `t_${i}` });
      }
      return pts;
    }
    case "bars_3d": {
      const buckets = [-0.75, -0.25, 0.25, 0.75];
      const depths = [-0.65, -0.2, 0.25, 0.7];
      let idx = 0;
      for (const x of buckets) {
        for (const z of depths) {
          const prob = clamp(0.18 + rand() * 0.74, 0.1, 0.95);
          pts.push({ x, y: prob * 2 - 1, z, val: prob, label: `bar_${idx++}` });
        }
      }
      return pts;
    }
    case "trajectory": {
      for (let i = 0; i < 48; i++) {
        const t = i / 47;
        const angle = t * Math.PI * 2.6;
        const r = 0.22 + 0.58 * t;
        const x = Math.cos(angle) * r;
        const y = Math.sin(t * Math.PI * 2.0) * 0.45 + 0.1;
        const z = Math.sin(angle) * r * 0.85;
        const stress = clamp(0.15 + 0.7 * Math.sin(t * Math.PI) ** 2, 0, 1);
        pts.push({ x, y, z, val: stress, label: `step_${i}` });
      }
      return pts;
    }
    case "cube": {
      for (let i = 0; i < 52; i++) {
        const x = (rand() - 0.5) * 1.75;
        const y = (rand() - 0.5) * 1.75;
        const z = (rand() - 0.5) * 1.75;
        pts.push({ x, y, z, val: x, label: `meta_${i}` });
      }
      return pts;
    }
    default:
      return [];
  }
}

// ---------------------------------------------------------------------------
// Surface BufferGeometry builder
// ---------------------------------------------------------------------------

function buildSurfaceGeometry(
  grid: number[][],
  colorMode: "cga" | "terrain" | "plane" | "ribbon",
  yOffset = 0,
  yScale = 0.65,
): THREE.BufferGeometry {
  const rows = grid.length;
  const cols = rows > 0 ? grid[0].length : 0;
  const geom = new THREE.BufferGeometry();
  if (rows < 2 || cols < 2) return geom;

  const positions = new Float32Array(rows * cols * 3);
  const colors = new Float32Array(rows * cols * 3);
  const indices: number[] = [];

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const rawCell = grid[i]?.[j];
      const v = typeof rawCell === "number" && Number.isFinite(rawCell) ? rawCell : 0;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
    minV = -1;
    maxV = 1;
  }
  const span = Math.max(maxV - minV, 1e-4);

  const tmpColor = new THREE.Color();
  for (let i = 0; i < rows; i++) {
    const z = (i / (rows - 1)) * 2.0 - 1.0;
    for (let j = 0; j < cols; j++) {
      const x = (j / (cols - 1)) * 2.0 - 1.0;
      const rawCell = grid[i]?.[j];
      const raw = typeof rawCell === "number" && Number.isFinite(rawCell) ? rawCell : 0;
      const y = raw * yScale + yOffset;
      const idx = (i * cols + j) * 3;
      positions[idx] = x;
      positions[idx + 1] = y;
      positions[idx + 2] = z;

      if (colorMode === "terrain") {
        if (raw >= 0) {
          tmpColor.lerpColors(COLOR_CYAN, COLOR_GREEN, clamp(raw * 1.25, 0, 1));
        } else {
          tmpColor.lerpColors(COLOR_SLATE, COLOR_RED, clamp(-raw * 1.25, 0, 1));
        }
      } else if (colorMode === "plane") {
        const u = (raw - minV) / span;
        tmpColor.lerpColors(COLOR_BLUE, COLOR_CYAN, u);
      } else if (colorMode === "ribbon") {
        const u = (raw - minV) / span;
        tmpColor.lerpColors(COLOR_BLUE, COLOR_CYAN, u);
      } else {
        const u = (raw - minV) / span;
        tmpColor.copy(colorFromUnit(u, "cga"));
      }

      colors[idx] = tmpColor.r;
      colors[idx + 1] = tmpColor.g;
      colors[idx + 2] = tmpColor.b;
    }
  }

  for (let i = 0; i < rows - 1; i++) {
    for (let j = 0; j < cols - 1; j++) {
      const a = i * cols + j;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

// ---------------------------------------------------------------------------
// Reusable CAD Stage & Reference Planes
// ---------------------------------------------------------------------------

function CadStage() {
  return (
    <group>
      {/* Subtle 3D CAD perspective wireframe grid floor */}
      <gridHelper args={[2.6, 14, "#1E3A5F", "#0F1D33"]} position={[0, -1.05, 0]} />

      {/* Translucent cool-blue CAD reference planes */}
      <mesh position={[0, 0, -1.06]}>
        <planeGeometry args={[2.2, 2.1]} />
        <meshBasicMaterial
          color="#1E40AF"
          transparent
          opacity={0.055}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <mesh position={[-1.06, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
        <planeGeometry args={[2.2, 2.1]} />
        <meshBasicMaterial
          color="#1E40AF"
          transparent
          opacity={0.045}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>

      {/* Crisp CAD corner axis hairlines */}
      <Line
        points={[
          [-1.05, -1.04, -1.05],
          [1.08, -1.04, -1.05],
        ]}
        color="#06B6D4"
        lineWidth={1}
        transparent
        opacity={0.45}
      />
      <Line
        points={[
          [-1.05, -1.04, -1.05],
          [-1.05, 1.05, -1.05],
        ]}
        color="#22C55E"
        lineWidth={1}
        transparent
        opacity={0.45}
      />
      <Line
        points={[
          [-1.05, -1.04, -1.05],
          [-1.05, -1.04, 1.08],
        ]}
        color="#F59E0B"
        lineWidth={1}
        transparent
        opacity={0.45}
      />
    </group>
  );
}

// ---------------------------------------------------------------------------
// Reusable Instanced Glowing Spheres
// ---------------------------------------------------------------------------

function InstancedPointCloud({
  points,
  colorFn,
  radius = 0.042,
  opacity = 0.92,
  scaleFn,
}: {
  points: Point3D[];
  colorFn: (p: Point3D) => THREE.Color;
  radius?: number;
  opacity?: number;
  scaleFn?: (p: Point3D) => number;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      dummy.position.set(p.x, p.y, p.z);
      const s = scaleFn ? scaleFn(p) : 1;
      dummy.scale.setScalar(s);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, colorFn(p));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [points, colorFn, scaleFn, dummy]);

  if (points.length === 0) return null;

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, points.length]}>
      <sphereGeometry args={[radius, 12, 12]} />
      <meshStandardMaterial
        toneMapped={false}
        roughness={0.22}
        metalness={0.1}
        transparent={opacity < 1}
        opacity={opacity}
        emissive="#1e293b"
        emissiveIntensity={0.45}
      />
    </instancedMesh>
  );
}

// ---------------------------------------------------------------------------
// 1. scatter_plane (SVM Relevance Hyperplane)
// ---------------------------------------------------------------------------

function ScatterPlaneScene({
  points,
  surface,
  isFallback,
}: {
  points: Point3D[];
  surface?: number[][];
  isFallback: boolean;
}) {
  const grid = useMemo(
    () => (surface && surface.length > 1 ? surface : fallbackSurface(12, 12, 0.4, 0.35)),
    [surface],
  );
  const geom = useMemo(() => buildSurfaceGeometry(grid, "plane", 0, 0.55), [grid]);

  useEffect(() => () => geom.dispose(), [geom]);

  const colorFn = useMemo(
    () => (p: Point3D) => colorFromUnit(p.val, "rg"),
    [],
  );

  return (
    <group>
      {/* Translucent tilted separating hyperplane + wireframe */}
      <group rotation={[0.14, 0, -0.16]}>
        <mesh geometry={geom}>
          <meshStandardMaterial
            vertexColors
            transparent
            opacity={0.16}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
        <mesh geometry={geom}>
          <meshBasicMaterial
            color="#38BDF8"
            wireframe
            transparent
            opacity={0.34}
          />
        </mesh>
      </group>

      <InstancedPointCloud
        points={points}
        colorFn={colorFn}
        radius={0.044}
        opacity={isFallback ? 0.55 : 0.95}
      />
    </group>
  );
}

// ---------------------------------------------------------------------------
// 2. constellation (LLM News Event Constellation)
// ---------------------------------------------------------------------------

function ConstellationScene({
  points,
  isFallback,
}: {
  points: Point3D[];
  isFallback: boolean;
}) {
  const colorFn = useMemo(
    () => (p: Point3D) => colorFromSigned(p.val),
    [],
  );
  const scaleFn = useMemo(
    () => (p: Point3D) => 0.75 + clamp((p.y + 1) / 2, 0, 1) * 0.65,
    [],
  );

  // Build subtle synapse connections between nearby nodes (capped for crispness)
  const edges = useMemo(() => {
    const segs: Array<[[number, number, number], [number, number, number]]> = [];
    const maxNodes = Math.min(points.length, 90);
    for (let i = 0; i < maxNodes; i++) {
      const a = points[i];
      let nearestIdx = -1;
      let nearestDist = Infinity;
      let secondIdx = -1;
      let secondDist = Infinity;
      for (let j = i + 1; j < maxNodes; j++) {
        const b = points[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dz = a.z - b.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < nearestDist) {
          secondDist = nearestDist;
          secondIdx = nearestIdx;
          nearestDist = d2;
          nearestIdx = j;
        } else if (d2 < secondDist) {
          secondDist = d2;
          secondIdx = j;
        }
      }
      if (nearestIdx !== -1 && nearestDist < 0.85) {
        const b = points[nearestIdx];
        segs.push([
          [a.x, a.y, a.z],
          [b.x, b.y, b.z],
        ]);
      }
      if (secondIdx !== -1 && secondDist < 0.45 && segs.length < 110) {
        const b = points[secondIdx];
        segs.push([
          [a.x, a.y, a.z],
          [b.x, b.y, b.z],
        ]);
      }
      if (segs.length >= 110) break;
    }
    return segs;
  }, [points]);

  return (
    <group>
      {edges.map((seg, idx) => (
        <Line
          key={idx}
          points={seg}
          color="#06B6D4"
          lineWidth={0.8}
          transparent
          opacity={isFallback ? 0.16 : 0.28}
        />
      ))}
      <InstancedPointCloud
        points={points}
        colorFn={colorFn}
        scaleFn={scaleFn}
        radius={0.042}
        opacity={isFallback ? 0.55 : 0.96}
      />
    </group>
  );
}

// ---------------------------------------------------------------------------
// 3. surface_points (MLP Alpha Surface)
// ---------------------------------------------------------------------------

function SurfacePointsScene({
  points,
  surface,
  isFallback,
}: {
  points: Point3D[];
  surface?: number[][];
  isFallback: boolean;
}) {
  const grid = useMemo(
    () => (surface && surface.length > 1 ? surface : fallbackSurface(16, 16, 1.1, 0.85)),
    [surface],
  );
  const geom = useMemo(() => buildSurfaceGeometry(grid, "cga", -0.1, 0.72), [grid]);

  useEffect(() => () => geom.dispose(), [geom]);

  const colorFn = useMemo(
    () => (p: Point3D) => colorFromUnit((p.val + 1) / 2, "cga"),
    [],
  );

  return (
    <group>
      <mesh geometry={geom}>
        <meshStandardMaterial
          vertexColors
          transparent
          opacity={0.28}
          side={THREE.DoubleSide}
          roughness={0.35}
          depthWrite={false}
        />
      </mesh>
      <mesh geometry={geom}>
        <meshBasicMaterial
          vertexColors
          wireframe
          transparent
          opacity={0.72}
        />
      </mesh>
      <InstancedPointCloud
        points={points}
        colorFn={colorFn}
        radius={0.036}
        opacity={isFallback ? 0.52 : 0.94}
      />
    </group>
  );
}

// ---------------------------------------------------------------------------
// 4. ribbon (CNN1 Temporal Feature Ribbon)
// ---------------------------------------------------------------------------

function RibbonScene({
  points,
  surface,
  isFallback,
}: {
  points: Point3D[];
  surface?: number[][];
  isFallback: boolean;
}) {
  const grid = useMemo(
    () => (surface && surface.length > 1 ? surface : fallbackSurface(14, 14, 1.9, 0.65)),
    [surface],
  );
  const geom = useMemo(() => buildSurfaceGeometry(grid, "ribbon", -0.15, 0.55), [grid]);

  useEffect(() => () => geom.dispose(), [geom]);

  const sortedLine = useMemo<[number, number, number][]>(() => {
    const copy = [...points].sort((a, b) => a.x - b.x);
    return copy.map((p) => [p.x, p.y, p.z]);
  }, [points]);

  const colorFn = useMemo(
    () => (p: Point3D) => colorFromUnit(p.val, "prob"),
    [],
  );

  return (
    <group>
      {/* Oscillating activation ribbon surface */}
      <mesh geometry={geom}>
        <meshStandardMaterial
          vertexColors
          transparent
          opacity={0.18}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <mesh geometry={geom}>
        <meshBasicMaterial
          color="#06B6D4"
          wireframe
          transparent
          opacity={0.32}
        />
      </mesh>

      {/* Bright neon green 3D waveform tracing points */}
      {sortedLine.length >= 2 && (
        <Line
          points={sortedLine}
          color="#22C55E"
          lineWidth={2.4}
          transparent
          opacity={isFallback ? 0.68 : 1.0}
        />
      )}

      <InstancedPointCloud
        points={points}
        colorFn={colorFn}
        radius={0.026}
        opacity={isFallback ? 0.45 : 0.85}
      />
    </group>
  );
}

// ---------------------------------------------------------------------------
// 5. bars_3d (Polymarket Macro Odds Manifold)
// ---------------------------------------------------------------------------

function Bars3DScene({
  points,
  isFallback,
}: {
  points: Point3D[];
  isFallback: boolean;
}) {
  // Cap to 64 crisp pillars so the grid stays legible
  const bars = useMemo(() => {
    if (points.length <= 64) return points;
    const step = Math.ceil(points.length / 64);
    return points.filter((_, idx) => idx % step === 0).slice(0, 64);
  }, [points]);

  const floorY = -1.0;

  return (
    <group>
      {bars.map((p, idx) => {
        const h = clamp(((p.y + 1) / 2) * 1.75 + 0.12, 0.12, 1.9);
        const col = colorFromUnit(p.val, "prob");
        const hex = "#" + col.getHexString();
        return (
          <group key={idx} position={[p.x, floorY + h / 2, p.z]}>
            <mesh>
              <boxGeometry args={[0.11, h, 0.11]} />
              <meshStandardMaterial
                color={hex}
                emissive={hex}
                emissiveIntensity={0.35}
                transparent
                opacity={isFallback ? 0.42 : 0.72}
                roughness={0.25}
              />
            </mesh>
            <mesh position={[0, h / 2 + 0.006, 0]}>
              <boxGeometry args={[0.115, 0.014, 0.115]} />
              <meshBasicMaterial
                color="#E2E8F0"
                transparent
                opacity={isFallback ? 0.45 : 0.85}
              />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

// ---------------------------------------------------------------------------
// 6. trajectory (Transformer + HMM Regime Simplex)
// ---------------------------------------------------------------------------

function PulsingHead({ position }: { position: [number, number, number] }) {
  const sphereRef = useRef<THREE.Mesh>(null);
  const ringRef = useRef<THREE.Mesh>(null);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const s = 1 + 0.28 * Math.sin(t * 4.2);
    if (sphereRef.current) {
      sphereRef.current.scale.setScalar(s);
    }
    if (ringRef.current) {
      ringRef.current.scale.setScalar(1 + 0.45 * Math.sin(t * 3.0));
      ringRef.current.rotation.z = t * 1.2;
      ringRef.current.rotation.x = t * 0.7;
    }
  });

  return (
    <group position={position}>
      <mesh ref={sphereRef}>
        <sphereGeometry args={[0.075, 16, 16]} />
        <meshStandardMaterial
          color="#FACC15"
          emissive="#FACC15"
          emissiveIntensity={1.2}
          toneMapped={false}
        />
      </mesh>
      <mesh ref={ringRef}>
        <torusGeometry args={[0.13, 0.012, 8, 24]} />
        <meshBasicMaterial color="#FACC15" transparent opacity={0.65} />
      </mesh>
    </group>
  );
}

function TrajectoryScene({
  points,
  isFallback,
}: {
  points: Point3D[];
  isFallback: boolean;
}) {
  const linePts = useMemo<[number, number, number][]>(
    () => points.map((p) => [p.x, p.y, p.z]),
    [points],
  );
  const vertexColors = useMemo<[number, number, number][]>(() => {
    return points.map((p) => {
      const c = colorFromUnit(1 - clamp(p.val, 0, 1), "rg");
      return [c.r, c.g, c.b];
    });
  }, [points]);

  const latest = linePts.length > 0 ? linePts[linePts.length - 1] : null;

  // Simplex reference vertices: Calm (+x), Normal (+y), Stress (-x, +z)
  const calmCorner: [number, number, number] = [0.95, -0.75, -0.45];
  const normalCorner: [number, number, number] = [0, 0.95, 0];
  const stressCorner: [number, number, number] = [-0.95, -0.75, 0.75];

  return (
    <group>
      {/* Simplex wireframe triangle */}
      <Line
        points={[calmCorner, normalCorner, stressCorner, calmCorner]}
        color="#1E40AF"
        lineWidth={1.1}
        transparent
        opacity={0.48}
      />

      {/* Corner reference markers */}
      <mesh position={calmCorner}>
        <octahedronGeometry args={[0.065, 0]} />
        <meshStandardMaterial color="#22C55E" emissive="#22C55E" emissiveIntensity={0.6} />
      </mesh>
      <mesh position={normalCorner}>
        <octahedronGeometry args={[0.065, 0]} />
        <meshStandardMaterial color="#06B6D4" emissive="#06B6D4" emissiveIntensity={0.6} />
      </mesh>
      <mesh position={stressCorner}>
        <octahedronGeometry args={[0.065, 0]} />
        <meshStandardMaterial color="#EF4444" emissive="#EF4444" emissiveIntensity={0.6} />
      </mesh>

      {/* Glowing regime path */}
      {linePts.length >= 2 && (
        <Line
          points={linePts}
          vertexColors={vertexColors}
          lineWidth={2.2}
          transparent
          opacity={isFallback ? 0.65 : 0.95}
        />
      )}

      {/* Pulsing yellow head at latest point */}
      {latest && <PulsingHead position={latest} />}
    </group>
  );
}

// ---------------------------------------------------------------------------
// 7. cube (Meta-Ensemble Conviction Cube)
// ---------------------------------------------------------------------------

function CubeScene({
  points,
  isFallback,
}: {
  points: Point3D[];
  isFallback: boolean;
}) {
  const edgesGeom = useMemo(() => {
    const box = new THREE.BoxGeometry(2.0, 2.0, 2.0);
    const edges = new THREE.EdgesGeometry(box);
    box.dispose();
    return edges;
  }, []);

  useEffect(() => () => edgesGeom.dispose(), [edgesGeom]);

  const colorFn = useMemo(
    () => (p: Point3D) => colorFromSigned(p.val),
    [],
  );
  const scaleFn = useMemo(
    () => (p: Point3D) => 0.75 + clamp((p.y + 1) / 2, 0, 1) * 0.6,
    [],
  );

  return (
    <group>
      {/* Translucent bounding cube */}
      <mesh>
        <boxGeometry args={[2.0, 2.0, 2.0]} />
        <meshBasicMaterial
          color="#1E40AF"
          transparent
          opacity={0.04}
          depthWrite={false}
        />
      </mesh>
      <lineSegments geometry={edgesGeom}>
        <lineBasicMaterial color="#1E3A5F" transparent opacity={0.85} />
      </lineSegments>

      {/* Subtle mid-score plane (x = 0) */}
      <mesh rotation={[0, Math.PI / 2, 0]}>
        <planeGeometry args={[2.0, 2.0]} />
        <meshBasicMaterial
          color="#06B6D4"
          transparent
          opacity={0.05}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>

      <InstancedPointCloud
        points={points}
        colorFn={colorFn}
        scaleFn={scaleFn}
        radius={0.045}
        opacity={isFallback ? 0.55 : 0.95}
      />
    </group>
  );
}

// ---------------------------------------------------------------------------
// 8. terrain (Market Transformer / Crypto L2 Orderbook Depth)
// ---------------------------------------------------------------------------

function TerrainScene({ surface }: { surface?: number[][] }) {
  const grid = useMemo(
    () => (surface && surface.length > 1 ? surface : fallbackSurface(14, 14, 2.2, 0.9)),
    [surface],
  );
  const geom = useMemo(() => buildSurfaceGeometry(grid, "terrain", -0.05, 0.85), [grid]);

  useEffect(() => () => geom.dispose(), [geom]);

  return (
    <group>
      <mesh geometry={geom}>
        <meshStandardMaterial
          vertexColors
          transparent
          opacity={0.34}
          side={THREE.DoubleSide}
          roughness={0.3}
          depthWrite={false}
        />
      </mesh>
      <mesh geometry={geom}>
        <meshBasicMaterial
          vertexColors
          wireframe
          transparent
          opacity={0.82}
        />
      </mesh>

      {/* Mid-price divider plane between Bids (>0) and Asks (<0) */}
      <mesh rotation={[0, Math.PI / 2, 0]}>
        <planeGeometry args={[2.05, 1.6]} />
        <meshBasicMaterial
          color="#1E40AF"
          transparent
          opacity={0.08}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}

// ---------------------------------------------------------------------------
// Scene Router
// ---------------------------------------------------------------------------

function ModelSceneContent({ model }: { model: Model3DItem }) {
  const { points, isFallback } = useMemo(() => {
    const raw = model.points ?? [];
    const needsFallback =
      model.kind !== "terrain" &&
      (raw.length === 0 ||
        ((model.kind === "trajectory" || model.kind === "ribbon") && raw.length < 2));
    return {
      points: needsFallback ? fallbackPoints(model) : raw,
      isFallback: needsFallback,
    };
  }, [model]);

  switch (model.kind) {
    case "scatter_plane":
      return (
        <ScatterPlaneScene
          points={points}
          surface={model.surface}
          isFallback={isFallback}
        />
      );
    case "constellation":
      return <ConstellationScene points={points} isFallback={isFallback} />;
    case "surface_points":
      return (
        <SurfacePointsScene
          points={points}
          surface={model.surface}
          isFallback={isFallback}
        />
      );
    case "ribbon":
      return (
        <RibbonScene
          points={points}
          surface={model.surface}
          isFallback={isFallback}
        />
      );
    case "bars_3d":
      return <Bars3DScene points={points} isFallback={isFallback} />;
    case "trajectory":
      return <TrajectoryScene points={points} isFallback={isFallback} />;
    case "cube":
      return <CubeScene points={points} isFallback={isFallback} />;
    case "terrain":
      return <TerrainScene surface={model.surface} />;
  }
}

// ---------------------------------------------------------------------------
// Exported Viewport Component
// ---------------------------------------------------------------------------

function WebGLContextCleanup() {
  const { gl } = useThree();
  useEffect(() => {
    return () => {
      try {
        gl.forceContextLoss();
        gl.dispose();
      } catch {
        // ignore if context already lost
      }
    };
  }, [gl]);
  return null;
}

export function Model3DViewport({ model, expanded = false }: Model3DViewportProps) {
  const safeModel = useMemo<Model3DItem>(() => {
    const cleanPoints = model.points?.map((p) => ({
      ...p,
      x: Number.isFinite(p.x) ? p.x : 0,
      y: Number.isFinite(p.y) ? p.y : 0,
      z: Number.isFinite(p.z) ? p.z : 0,
      val: Number.isFinite(p.val) ? p.val : 0,
    }));
    const cleanSurface = hasValidSurface(model.surface) ? model.surface : undefined;
    return { ...model, points: cleanPoints, surface: cleanSurface };
  }, [model]);

  return (
    <div className="relative h-full w-full select-none bg-[#060B14]">
      <Canvas
        dpr={[1, expanded ? 2 : 1.5]}
        camera={{
          position: expanded ? [2.6, 1.9, 2.8] : [2.85, 2.05, 3.05],
          fov: expanded ? 40 : 42,
          near: 0.1,
          far: 50,
        }}
        gl={{ antialias: true, alpha: false, powerPreference: "high-performance" }}
      >
        <WebGLContextCleanup />
        <color attach="background" args={["#060B14"]} />
        <fog attach="fog" args={["#060B14", 6.0, 12.5]} />

        <ambientLight intensity={0.65} color="#CBD5E1" />
        <pointLight position={[3.5, 4.0, 3.5]} intensity={1.35} color="#E0F2FE" />
        <pointLight position={[-3.5, -2.0, -3.0]} intensity={0.65} color="#3B82F6" />

        <CadStage />
        <ModelSceneContent model={safeModel} />

        <OrbitControls
          enableDamping
          dampingFactor={0.08}
          autoRotate
          autoRotateSpeed={0.55}
          minDistance={1.7}
          maxDistance={8.0}
        />
      </Canvas>
    </div>
  );
}
