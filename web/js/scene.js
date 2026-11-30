// Three.js classroom: Cycles-baked lightmaps for the room, live lighting for the teacher.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const TEACHER_SPOT = new THREE.Vector3(2.3, 0, -0.3);       // beside the board, in three.js (Y-up) space

export async function createScene(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xd9dee4);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.45;

  // matches the Blender "StudentView" camera (Blender Z-up -> three Y-up)
  const camera = new THREE.PerspectiveCamera(41, innerWidth / innerHeight, 0.05, 60);
  camera.position.set(0.45, 1.58, 4.6);
  const target = new THREE.Vector3(0.45, 1.42, -0.6);
  camera.lookAt(target);

  // lights for the teacher only (the room is lightmapped and unlit)
  scene.add(new THREE.HemisphereLight(0xfff6ea, 0x8a6d55, 0.75));
  const key = new THREE.DirectionalLight(0xfff1e2, 1.9);       // ceiling panels, slightly in front
  key.position.set(1.2, 3.4, 2.6);
  key.target.position.copy(TEACHER_SPOT).setY(1.3);
  const windowLight = new THREE.DirectionalLight(0xdce9ff, 1.1); // daylight from the left windows
  windowLight.position.set(-6, 2.2, 1.0);
  windowLight.target.position.copy(TEACHER_SPOT).setY(1.3);
  const rim = new THREE.DirectionalLight(0xffffff, 0.6);
  rim.position.set(3.5, 2.5, -2.5);
  rim.target.position.copy(TEACHER_SPOT).setY(1.4);
  scene.add(key, key.target, windowLight, windowLight.target, rim, rim.target);

  const loader = new GLTFLoader();
  const texLoader = new THREE.TextureLoader();
  const [gltf, meta] = await Promise.all([
    loader.loadAsync("/web/assets/classroom.glb"),
    fetch("/web/assets/lightmaps/lightmaps.json").then((r) => r.json()).catch(() => ({})),
  ]);
  const room = gltf.scene;
  let boardMesh = null, boardLight = null;

  for (const [objName, info] of Object.entries(meta)) {
    const obj = room.getObjectByName(objName);
    if (!obj) continue;
    let lm = null;
    if (info.lightmap) {
      lm = await texLoader.loadAsync(`/web/assets/${info.lightmap}`);
      lm.flipY = false;
      lm.channel = 1;                         // second UV set (Lightmap)
      lm.colorSpace = THREE.NoColorSpace;
    }
    obj.traverse((m) => {
      if (!m.isMesh) return;
      const old = m.material;
      if (info.emissive) {
        m.material = new THREE.MeshBasicMaterial({ map: old.map || null, color: old.map ? 0xffffff : 0xfffaf0 });
        return;
      }
      m.material = new THREE.MeshBasicMaterial({
        map: old.map || null, color: old.map ? 0xffffff : old.color, lightMap: lm, lightMapIntensity: (info.scale || 2) * Math.PI * 0.82,   // three's basic shader divides by PI
      });
      if (m.material.map) m.material.map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    });
    if (objName === "Baked_board") {
      obj.traverse((m) => { if (m.isMesh) boardMesh = m; });
      boardLight = { map: lm, intensity: (info.scale || 2) * Math.PI * 0.66 };
    }
  }
  scene.add(room);

  // soft contact shadow under the teacher (the room itself is baked)
  const sh = document.createElement("canvas");
  sh.width = sh.height = 128;
  const g = sh.getContext("2d").createRadialGradient(64, 64, 4, 64, 64, 64);
  g.addColorStop(0, "rgba(0,0,0,0.55)");
  g.addColorStop(0.5, "rgba(0,0,0,0.22)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  const sctx = sh.getContext("2d");
  sctx.fillStyle = g;
  sctx.fillRect(0, 0, 128, 128);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 0.75),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(sh), transparent: true, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.copy(TEACHER_SPOT).setY(0.004);
  scene.add(shadow);

  function resize() {
    const w = innerWidth, h = innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w / h < 1.4 ? 41 * (1.6 / (w / h)) ** 0.6 : 41;
    camera.updateProjectionMatrix();
  }
  addEventListener("resize", resize);
  resize();

  return { renderer, scene, camera, board: boardMesh, boardLight, loader };
}

// Load a teacher GLB, tune its materials for real-time skin, hair and eyes, and place it.
export async function loadTeacher(world, id) {
  const gltf = await world.loader.loadAsync(`/web/assets/teachers/${id}.glb`);
  const root = gltf.scene;
  root.position.copy(TEACHER_SPOT);
  root.traverse((o) => {
    if (!o.isMesh) return;
    o.frustumCulled = false;                  // skinned bounds don't follow the pose
    const m = o.material;
    const name = m.name || "";
    if (name.startsWith("Skin")) {
      // cheap subsurface look: a little of the albedo glows into the shadows
      m.emissive = new THREE.Color(0.10, 0.045, 0.035);
      m.emissiveMap = m.map;
      m.envMapIntensity = 0.6;
    } else if (name.startsWith("HairCap") || name === "Hair") {
      const hair = new THREE.MeshPhysicalMaterial({
        map: m.map, color: 0xffffff, roughness: 0.48, metalness: 0, vertexColors: !!o.geometry.attributes.color,
        alphaTest: 0.35, side: THREE.DoubleSide, anisotropy: 0.65, anisotropyRotation: Math.PI / 2,
        sheen: 0.4, sheenRoughness: 0.5, sheenColor: new THREE.Color(0.35, 0.3, 0.25), envMapIntensity: 0.5,
      });
      hair.alphaToCoverage = true;
      o.material = hair;
    } else if (name.startsWith("Cornea")) {
      o.material = new THREE.MeshPhysicalMaterial({
        color: 0x000000, roughness: 0.04, metalness: 0, transparent: true, opacity: 0.1, depthWrite: false,
        envMapIntensity: 1.2,
      });
      o.renderOrder = 2;
    } else if (name.startsWith("Lashes")) {
      m.roughness = 0.7;
    } else if (name.startsWith("Hijab") || name.startsWith("Dupatta")) {
      m.side = THREE.DoubleSide;
      m.roughness = 0.75;
    } else if (["Top", "Jacket", "Bottom", "TopSkirt"].some((p) => name.startsWith(p))) {
      m.roughness = Math.max(m.roughness, 0.75);
      m.side = THREE.DoubleSide;
    }
  });
  world.scene.add(root);
  return root;
}
