// Every section of the docs as a dot in space; similar sections sit close together.
import { BufferGeometry, Color, DirectionalLight, Float32BufferAttribute, Group, HemisphereLight, LineBasicMaterial, LineSegments, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene, SphereGeometry, Vector3, WebGLRenderer } from "./vendor/three.min.js";

const COLORS = { idle: new Color("#5f8f96"), found: new Color("#e9f4f3"), used: new Color("#ffd84a") };
const SIZES = { idle: 1, found: 1.45, used: 2.1 };
const still = matchMedia("(prefers-reduced-motion: reduce)");

export class LibraryMap {
  constructor(canvas, label, points) {
    this.canvas = canvas;
    this.label = label;
    this.renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new Scene();
    this.camera = new PerspectiveCamera(35, 1, 0.1, 20);
    this.world = new Group();
    this.scene.add(this.world, new HemisphereLight("#ffffff", "#16424d", 2.4));
    const sun = new DirectionalLight("#ffffff", 1.6);
    sun.position.set(2, 3, 4);
    this.scene.add(sun);

    this.load(points);

    this.turn = { x: 0.35, y: -0.5 };          // where the map is heading
    this.world.rotation.set(0.35, -0.5, 0);
    canvas.addEventListener("pointerdown", (e) => {
      this.drag = { x: e.clientX, y: e.clientY, start: { ...this.turn } };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (this.drag) {
        this.turn.y = this.drag.start.y + (e.clientX - this.drag.x) / 160;
        this.turn.x = Math.max(-1.2, Math.min(1.2, this.drag.start.x + (e.clientY - this.drag.y) / 160));
        this.wake();
      } else this.point(this.nearest(e));
    });
    for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => { this.drag = null; });
    canvas.addEventListener("pointerleave", () => this.point(null));
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
  }

  load(points) {                               // a new library: the main docs or a visitor's own
    this.world.clear();
    const ball = new SphereGeometry(0.026, 20, 14);
    this.dots = points.map((p) => {
      const dot = new Mesh(ball, new MeshStandardMaterial({ color: COLORS.idle, roughness: 0.55 }));
      dot.position.set(...p.xyz);
      dot.userData = { ...p, state: "idle" };
      this.world.add(dot);
      return dot;
    });
    this.byId = new Map(this.dots.map((d) => [d.userData.chunk_id, d]));
    this.pointed = null;
    this.joinDocuments();
    this.wake?.();
  }

  joinDocuments() {                            // faint lines from a page's centre to its sections
    const lines = [];
    for (const doc of new Set(this.dots.map((d) => d.userData.doc_id))) {
      const own = this.dots.filter((d) => d.userData.doc_id === doc);
      const centre = own.reduce((sum, d) => sum.add(d.position), new Vector3()).divideScalar(own.length);
      for (const d of own) lines.push(...centre.toArray(), ...d.position.toArray());
    }
    const shape = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(lines, 3));
    this.world.add(new LineSegments(shape, new LineBasicMaterial({ color: "#7fb0b5", transparent: true, opacity: 0.22 })));
  }

  resize() {
    const { clientWidth: w, clientHeight: hgt } = this.canvas.parentElement;
    if (!w || !hgt) return;
    this.renderer.setSize(w, hgt, false);
    this.camera.aspect = w / hgt;
    this.camera.position.z = 3.35 / Math.min(1, this.camera.aspect * 0.95);
    this.camera.updateProjectionMatrix();
    this.wake();
  }

  mark(found, used) {
    for (const d of this.dots) {
      const id = d.userData.chunk_id;
      d.userData.state = used.includes(id) ? "used" : found.includes(id) ? "found" : "idle";
    }
    const lit = used.length ? used : found;
    const middle = lit.map((id) => this.byId.get(id)?.position).filter(Boolean).reduce((sum, p) => sum.add(p), new Vector3());
    if (middle.lengthSq()) {                   // turn the evidence towards the reader, the short way round
      const target = Math.atan2(-middle.x, middle.z), now = this.turn.y;
      this.turn.y = now + Math.atan2(Math.sin(target - now), Math.cos(target - now));
    }
    this.wake();
  }

  spin(on) { this.spinning = on && !still.matches; this.wake(); }

  point(id) {
    if (id === this.pointed) return;
    this.pointed = id ?? null;
    this.wake();
  }

  nearest(e) {
    const r = this.canvas.getBoundingClientRect();
    let best = null, limit = 18;
    for (const d of this.dots) {
      const at = this.onScreen(d), gap = Math.hypot(at.x - (e.clientX - r.left), at.y - (e.clientY - r.top));
      if (gap < limit) { limit = gap; best = d.userData.chunk_id; }
    }
    return best;
  }

  onScreen(dot) {
    const v = dot.getWorldPosition(new Vector3()).project(this.camera);
    return { x: (v.x + 1) / 2 * this.canvas.clientWidth, y: (1 - v.y) / 2 * this.canvas.clientHeight };
  }

  wake() { if (!this.frame) this.frame = requestAnimationFrame(() => this.draw()); }

  draw() {                                     // runs only while something is moving
    this.frame = null;
    if (this.spinning) this.turn.y += 0.012;
    const ease = still.matches ? 1 : 0.09, { rotation } = this.world;
    const gap = { x: this.turn.x - rotation.x, y: this.turn.y - rotation.y };
    rotation.x += gap.x * ease;
    rotation.y += gap.y * ease;
    let moving = this.spinning || Math.abs(gap.x) + Math.abs(gap.y) > 0.002;
    for (const d of this.dots) {
      const { state, chunk_id } = d.userData;
      const size = SIZES[state] * (chunk_id === this.pointed ? 1.6 : 1);
      if (Math.abs(size - d.scale.x) > 0.01) moving = true;
      d.scale.setScalar(d.scale.x + (size - d.scale.x) * (still.matches ? 1 : 0.16));
      d.material.color.lerp(COLORS[state], still.matches ? 1 : 0.16);
    }
    this.renderer.render(this.scene, this.camera);
    const dot = this.byId.get(this.pointed);
    this.label.hidden = !dot;
    if (dot) {
      this.label.textContent = dot.userData.section;
      const at = this.onScreen(dot), room = this.canvas.clientWidth - this.label.offsetWidth - 8;
      this.label.style.translate = `${Math.max(8, Math.min(room, at.x - this.label.offsetWidth / 2))}px ${Math.max(0, at.y - 46)}px`;
    }
    if (moving) this.wake();
  }
}
