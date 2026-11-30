// Teacher animation for the MakeHuman-rigged characters (163-bone skeleton).
//
// Every joint is driven by a rotation expressed in the teacher's own rest space
// (teacher faces +Z, +X is the teacher's left), so the motion does not depend on
// bone roll. Lip sync, blinking, smiles and brow raises use morph targets.
import * as THREE from "three";

const VISEMES = ["viseme_sil", "viseme_aa", "viseme_E", "viseme_O", "viseme_PP", "viseme_FF"];

function letterViseme(c) {
  if ("ah".includes(c)) return "viseme_aa";
  if ("eiy".includes(c)) return "viseme_E";
  if ("ouw".includes(c)) return "viseme_O";
  if ("pbm".includes(c)) return "viseme_PP";
  if ("fv".includes(c)) return "viseme_FF";
  if (" ,.;:".includes(c)) return "viseme_sil";
  return "viseme_E";
}
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
const clean = (n) => n.replace(/[\s\[\]\.:\/]/g, "");

// Poses: angles in radians. arm: down (lower the A-pose arm), fwd (raise forward), out (raise sideways), elbow (bend)
const POSES = {
  idle:        { yaw: 0.00, lean: 0.00, headP: 0.02, headY: 0.00, headR: 0.00, L: { down: 0.70, fwd: 0.12, elbow: 0.30 }, R: { down: 0.70, fwd: 0.12, elbow: 0.30 }, smile: 0.12, brows: 0.0 },
  talk:        { yaw: 0.04, lean: 0.03, headP: 0.00, headY: 0.06, headR: 0.00, L: { down: 0.66, fwd: 0.35, elbow: 0.95 }, R: { down: 0.66, fwd: 0.35, elbow: 0.95 }, smile: 0.15, brows: 0.1 },
  explain:     { yaw: -0.10, lean: 0.04, headP: 0.02, headY: -0.10, headR: 0.03, L: { down: 0.70, fwd: 0.30, elbow: 1.30 }, R: { down: 0.35, fwd: 0.70, elbow: 0.90 }, smile: 0.18, brows: 0.25 },
  point_board: { yaw: -0.38, lean: 0.00, headP: 0.00, headY: -0.45, headR: 0.00, L: { down: 0.78, fwd: 0.15, elbow: 0.45 }, R: { down: -0.25, fwd: 0.35, elbow: 0.15 }, smile: 0.1, brows: 0.2, gaze: "board" },
  listen:      { yaw: 0.00, lean: 0.07, headP: 0.08, headY: 0.05, headR: 0.10, L: { down: 0.70, fwd: 0.40, elbow: 1.20 }, R: { down: 0.70, fwd: 0.40, elbow: 1.20 }, smile: 0.25, brows: 0.35 },
  think:       { yaw: 0.05, lean: 0.00, headP: -0.10, headY: 0.15, headR: -0.06, L: { down: 0.70, fwd: 0.45, elbow: 1.45 }, R: { down: 0.55, fwd: 0.75, elbow: 2.15 }, smile: 0.0, brows: -0.2, gaze: "up" },
  ask:         { yaw: 0.00, lean: 0.05, headP: 0.03, headY: 0.00, headR: 0.08, L: { down: 0.45, fwd: 0.60, elbow: 1.00 }, R: { down: 0.45, fwd: 0.60, elbow: 1.00 }, smile: 0.35, brows: 0.6 },
  nod:         { yaw: 0.00, lean: 0.03, headP: 0.06, headY: 0.00, headR: 0.00, L: { down: 0.72, fwd: 0.25, elbow: 0.80 }, R: { down: 0.72, fwd: 0.25, elbow: 0.80 }, smile: 0.45, brows: 0.2 },
  calm:        { yaw: 0.00, lean: 0.02, headP: 0.05, headY: 0.00, headR: 0.05, L: { down: 0.70, fwd: 0.38, elbow: 1.15 }, R: { down: 0.70, fwd: 0.38, elbow: 1.15 }, smile: 0.2, brows: 0.15 },
  wave:        { yaw: 0.05, lean: 0.00, headP: 0.00, headY: 0.05, headR: 0.05, L: { down: -0.90, fwd: 0.20, elbow: 1.30 }, R: { down: 0.78, fwd: 0.15, elbow: 0.40 }, smile: 0.7, brows: 0.3 },
};

export class Avatar {
  constructor(root, camera) {
    this.root = root;
    this.camera = camera;
    this.bones = {};
    root.traverse((o) => { if (o.isBone) this.bones[clean(o.name)] = o; });
    this.morphMeshes = [];
    root.traverse((o) => { if (o.isMesh && o.morphTargetDictionary && "blink" in o.morphTargetDictionary) this.morphMeshes.push(o); });
    root.updateMatrixWorld(true);
    const rootInv = new THREE.Quaternion();
    root.getWorldQuaternion(rootInv).invert();
    this.rest = {};
    for (const [name, b] of Object.entries(this.bones)) {
      const pw = new THREE.Quaternion();
      if (b.parent) b.parent.getWorldQuaternion(pw);
      pw.premultiply(rootInv);                     // parent rest orientation in teacher space
      this.rest[name] = { q0: b.quaternion.clone(), p0: pw, p0i: pw.clone().invert() };
    }
    // elbow hinge: perpendicular to the rest upper arm and the forward axis, so the forearm bends toward the class
    this.hinge = {};
    const fwd = new THREE.Vector3(0, 0, 1);
    for (const side of ["L", "R"]) {
      const a = this.bones[`upperarm01${side}`], b = this.bones[`lowerarm01${side}`], c = this.bones[`wrist${side}`];
      if (!a || !b) continue;
      const pa = new THREE.Vector3(), pb = new THREE.Vector3();
      (c || b).getWorldPosition(pb); b.getWorldPosition(pa);
      const u = pb.sub(pa).normalize();
      this.hinge[side] = new THREE.Vector3().crossVectors(u, fwd).normalize();
    }
    this.weights = {};
    this.visemeTrack = null;
    this.speaking = false;
    this.energy = 0;
    this.gesture = "idle";
    this.gestureT = 0;
    this.pose = structuredClone(POSES.idle);
    this.target = structuredClone(POSES.idle);
    this.nextBlink = 1.2;
    this.blinkT = -1;
    this.saccade = { yaw: 0, pitch: 0, next: 0.8 };
    this.clock = new THREE.Clock();
    this._q = new THREE.Quaternion();
    this._e = new THREE.Euler();
  }

  // ------------------------------------------------------------ public API
  setGesture(name) {
    this.gesture = POSES[name] ? name : "talk";
    this.gestureT = 0;
    this.target = structuredClone(POSES[this.gesture]);
  }
  playVisemes(items, durationS) {
    this.visemeTrack = { start: performance.now() / 1000, items: items.map((it) => ({ t: it.t, v: it.v.startsWith("viseme_") ? it.v : `viseme_${it.v}` })), dur: durationS };
    this.speaking = true;
  }
  playText(text, rateCharsPerS = 14) {
    const chars = text.toLowerCase().replace(/[^a-z ,.;:]/g, "").split("");
    const step = 1 / rateCharsPerS;
    this.visemeTrack = { start: performance.now() / 1000, items: chars.map((c, i) => ({ t: i * step, v: letterViseme(c) })), dur: chars.length * step };
    this.speaking = true;
  }
  syncWord(text, charIndex) {
    if (!this.visemeTrack) return;
    const now = performance.now() / 1000 - this.visemeTrack.start;
    this.visemeTrack.start += now - charIndex / 14;
  }
  stopSpeaking() { this.speaking = false; this.visemeTrack = null; }

  // ------------------------------------------------------------ internals
  _viseme() {
    const tr = this.visemeTrack;
    if (!tr) return "viseme_sil";
    const t = performance.now() / 1000 - tr.start;
    if (t > tr.dur + 0.15) { this.visemeTrack = null; return "viseme_sil"; }
    let v = "viseme_sil";
    for (const it of tr.items) { if (it.t <= t) v = it.v; else break; }
    return v;
  }

  _setMorph(name, value) {
    for (const m of this.morphMeshes) {
      const i = m.morphTargetDictionary[name];
      if (i !== undefined) m.morphTargetInfluences[i] = value;
    }
  }

  // rotate a bone by an euler (x, y, z) given in teacher space, around its own pivot
  _drive(name, x, y, z, order = "YXZ") {
    const b = this.bones[name], r = this.rest[name];
    if (!b) return;
    this._q.setFromEuler(this._e.set(x, y, z, order));
    b.quaternion.copy(r.p0i).multiply(this._q).multiply(r.p0).multiply(r.q0);
  }

  _driveAxis(name, axis, angle) {
    const b = this.bones[name], r = this.rest[name];
    if (!b || !axis) return;
    this._q.setFromAxisAngle(axis, angle);
    b.quaternion.copy(r.p0i).multiply(this._q).multiply(r.p0).multiply(r.q0);
  }

  _arm(side, a, beat) {
    const s = side === "L" ? 1 : -1;               // teacher's left arm is on +X
    // lower the arm from the A-pose (about Z), raise it forward (about X)
    this._drive(`upperarm01${side}`, -a.fwd - beat * 0.3, 0, -s * a.down, "ZXY");
    // bend the elbow about its hinge so the forearm comes toward the class
    this._driveAxis(`lowerarm01${side}`, this.hinge[side], a.elbow + beat * 0.6);
    this._drive(`wrist${side}`, 0.1, 0, s * 0.1);
  }

  update() {
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const t = this.clock.elapsedTime;
    this.gestureT += dt;
    if (["point_board", "nod", "ask", "wave", "explain"].includes(this.gesture) && this.gestureT > 2.8) this.setGesture(this.speaking ? "talk" : "idle");
    if (this.gesture === "talk" && !this.speaking && this.gestureT > 0.8) this.setGesture("idle");

    // blend toward the target pose
    const k = 1 - Math.exp(-dt * 5);
    const lerp = (a, b) => a + (b - a) * k;
    for (const key of ["yaw", "lean", "headP", "headY", "headR", "smile", "brows"]) this.pose[key] = lerp(this.pose[key], this.target[key]);
    for (const side of ["L", "R"]) for (const key of ["down", "fwd", "elbow"]) this.pose[side][key] = lerp(this.pose[side][key], this.target[side][key]);
    this.pose.gaze = this.target.gaze;
    const p = this.pose;

    // speech energy -> beat gestures and nods
    const v = this._viseme();
    const open = v === "viseme_aa" ? 1 : v === "viseme_O" ? 0.8 : v === "viseme_E" ? 0.6 : 0.1;
    this.energy += ((this.visemeTrack ? open : 0) - this.energy) * (1 - Math.exp(-dt * 10));
    const beat = this.speaking ? Math.sin(t * 4.7) * 0.07 * this.energy : 0;

    const breathe = Math.sin(t * 1.5) * 0.012;
    const sway = Math.sin(t * 0.4) * 0.03;
    this._drive("spine03", p.lean * 0.4 + breathe, p.yaw * 0.4 + sway * 0.5, Math.sin(t * 0.33) * 0.01);
    this._drive("spine01", p.lean * 0.6, p.yaw * 0.6, 0);
    const nod = this.gesture === "nod" ? Math.sin(this.gestureT * 9) * 0.12 * Math.max(0, 1 - this.gestureT / 1.4) : 0;
    this._drive("neck01", (p.headP + nod) * 0.4, p.headY * 0.4, p.headR * 0.4);
    this._drive("head", (p.headP + nod) * 0.6 + beat * 0.5 + Math.sin(t * 0.9) * 0.012,
                p.headY * 0.6 + Math.sin(t * 0.37) * 0.03, p.headR * 0.6 + Math.sin(t * 0.53) * 0.012);
    this._arm("L", p.L, beat);
    this._arm("R", p.R, -beat);
    if (this.gesture === "wave") this._driveAxis("lowerarm01L", this.hinge.L, p.L.elbow + Math.sin(this.gestureT * 9) * 0.3);

    // eyes: look at the class (camera) with small saccades; glance at the board when pointing
    this.saccade.next -= dt;
    if (this.saccade.next <= 0) {
      this.saccade = { yaw: (Math.random() - 0.5) * 0.12, pitch: (Math.random() - 0.5) * 0.06, next: 0.6 + Math.random() * 2.2 };
    }
    let gy = this.saccade.yaw - p.headY * 0.5, gp = this.saccade.pitch;
    if (p.gaze === "board") { gy = -0.45; gp = 0.05; }
    if (p.gaze === "up") { gy = 0.2; gp = -0.25; }
    for (const side of ["L", "R"]) this._drive(`eye${side}`, gp, gy, 0);

    // lip sync
    const km = 1 - Math.exp(-dt * 22);
    for (const name of VISEMES) {
      const target = name === v ? (name === "viseme_sil" ? 0 : 0.9) : 0;
      this.weights[name] = (this.weights[name] || 0) + (target - (this.weights[name] || 0)) * km;
      this._setMorph(name, this.weights[name]);
    }
    this._setMorph("smile", Math.max(0, p.smile) * (this.visemeTrack ? 0.5 : 1));
    this._setMorph("brows_up", Math.max(0, p.brows));
    this._setMorph("brows_frown", Math.max(0, -p.brows));

    // blinking
    this.nextBlink -= dt;
    if (this.nextBlink <= 0 && this.blinkT < 0) { this.blinkT = 0; this.nextBlink = 2 + Math.random() * 4; }
    let blink = 0;
    if (this.blinkT >= 0) {
      this.blinkT += dt;
      blink = this.blinkT < 0.07 ? ease(this.blinkT / 0.07) : ease(Math.max(0, 1 - (this.blinkT - 0.07) / 0.11));
      if (this.blinkT > 0.18) this.blinkT = -1;
    }
    this._setMorph("blink", blink);
  }
}
