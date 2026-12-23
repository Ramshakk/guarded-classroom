// Classroom screen: scene, teacher picker, whiteboard, speech and the server link.
import { createScene, loadTeacher } from "./scene.js";
import { Avatar } from "./avatar.js";
import { Whiteboard } from "./board.js";
import { Speech } from "./speech.js";

const $ = (id) => document.getElementById(id);
const statusEl = $("status"), subtitleEl = $("subtitle"), heardEl = $("heard");
const store = { get: (k) => { try { return localStorage.getItem(k); } catch (_) { return null; } },
                set: (k, v) => { try { localStorage.setItem(k, v); } catch (_) {} } };

const [config, lessons, teachers] = await Promise.all([
  fetch("/api/config").then((r) => r.json()),
  fetch("/api/lessons").then((r) => r.json()),
  fetch("/web/assets/teachers/teachers.json").then((r) => r.json()),
]);
for (const l of lessons) $("lesson").append(new Option(`${l.title} (${l.subject})`, l.file));

// ----------------------------------------------------------- teacher picker
let selected = teachers.find((t) => t.id === store.get("teacher")) || teachers[0];
function renderPicker(container, onPick) {
  container.innerHTML = "";
  const groups = {};
  for (const t of teachers) (groups[t.background] ||= []).push(t);
  for (const t of teachers) {
    const card = document.createElement("button");
    card.className = "tcard" + (t.id === selected.id ? " on" : "");
    card.innerHTML = `<img src="/web/assets/teachers/${t.id}.jpg" alt=""><span class="tname">${t.name}</span><span class="tbg">${t.background}</span>`;
    card.onclick = () => { selected = t; store.set("teacher", t.id); renderPicker(container, onPick); onPick && onPick(t); };
    container.append(card);
  }
}

let world;
try {
  world = await createScene($("scene"));
} catch (err) {
  statusEl.textContent = "Could not load the classroom. Run the Blender builds first.";
  throw err;
}
const board = new Whiteboard(world.board, world.boardLight);

let avatar = null, teacherRoot = null, loadingTeacher = null;
const avatarProxy = new Proxy({}, { get: (_, k) => (avatar ? (typeof avatar[k] === "function" ? avatar[k].bind(avatar) : avatar[k]) : () => {}) });

async function setTeacher(t) {
  statusEl.textContent = `Loading ${t.name}…`;
  const job = (loadingTeacher = loadTeacher(world, t.id));
  const root = await job;
  if (job !== loadingTeacher) { world.scene.remove(root); return; }   // a newer choice won
  if (teacherRoot) world.scene.remove(teacherRoot);
  teacherRoot = root;
  avatar = new Avatar(root, world.camera);
  speech.setTeacherVoice(t.voice);
  $("teacherName").textContent = t.name;
  statusEl.textContent = "Ready";
}

// ----------------------------------------------------------- server link
const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/classroom`);
ws.binaryType = "arraybuffer";
const send = (msg) => ws.readyState === 1 && ws.send(JSON.stringify(msg));

const speech = new Speech({
  avatar: avatarProxy, config,
  onBargeIn: () => { avatar && avatar.setGesture("listen"); send({ type: "barge_in" }); },
  onUtterance: (text) => { showHeard(text); send({ type: "utterance", text, final: true }); },
  onInterim: (text) => showHeard(text + "…"),
  onSpeechDone: (id) => send({ type: "speech_done", id }),
  onMicStatus: (text, off) => {
    $("micNote").textContent = text;
    $("micNote").classList.toggle("hidden", !text);
    if (off) { $("micBtn").textContent = "Mic off"; $("micBtn").classList.add("off"); $("micBtn").disabled = true; }
  },
  sendAudio: (buf) => ws.readyState === 1 && ws.send(buf),
});
speechSynthesis.onvoiceschanged = () => speech._pickVoice();
await setTeacher(selected);
renderPicker($("picker"), (t) => setTeacher(t));
renderPicker($("pickerLive"), (t) => { setTeacher(t); $("switcher").classList.add("hidden"); });

let heardTimer;
function showHeard(text) {
  heardEl.textContent = `Heard: ${text}`;
  heardEl.classList.remove("hidden");
  clearTimeout(heardTimer);
  heardTimer = setTimeout(() => heardEl.classList.add("hidden"), 3500);
}

ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  switch (msg.type) {
    case "speak":
      subtitleEl.textContent = msg.text;
      subtitleEl.classList.remove("hidden");
      avatar && avatar.setGesture(msg.gesture || "talk");
      speech.speak(msg);
      break;
    case "stop_speaking": speech.stop(true); break;
    case "board": board.apply(msg.commands); break;
    case "error": $("micNote").textContent = msg.text; $("micNote").classList.remove("hidden"); break;
    case "gesture": avatar && avatar.setGesture(msg.name); break;
    case "state":
      statusEl.textContent = { TEACHING: "Teaching", LISTENING: "Listening…", THINKING: "Thinking…", ANSWERING: "Answering",
        PAUSED: "Paused by teacher", ENDED: "Lesson ended", IDLE: "Ready" }[msg.state] || msg.state;
      statusEl.className = `pill ${msg.state}`;
      if ((msg.state === "PAUSED" || msg.state === "ENDED") && avatar) avatar.setGesture("idle");
      break;
  }
};

// ----------------------------------------------------------- UI
$("startBtn").onclick = async () => {
  $("start").classList.add("hidden");
  $("controls").classList.remove("hidden");
  // the lesson does not wait for a speech download
  send({ type: "start", lesson: $("lesson").value, teacher: selected.id });
  try { await speech.startMic(); } catch (e) { console.warn("mic unavailable:", e); $("micBtn").textContent = "Mic off"; $("micBtn").classList.add("off"); }
};
$("lostBtn").onclick = () => send({ type: "lost" });
$("micBtn").onclick = () => {
  const on = !speech.micOn;
  speech.setMic(on);
  $("micBtn").textContent = on ? "Mic on" : "Mic off";
  $("micBtn").classList.toggle("off", !on);
};
$("askForm").onsubmit = (e) => {
  e.preventDefault();
  const text = $("askInput").value.trim();
  if (!text) return;
  speech.stop(true);
  send({ type: "utterance", text, final: true });
  showHeard(text);
  $("askInput").value = "";
};
$("teacherBtn").onclick = () => $("switcher").classList.toggle("hidden");
$("closeSwitcher").onclick = () => $("switcher").classList.add("hidden");
$("fsBtn").onclick = () => document.documentElement.requestFullscreen?.();

// debug hook for automated checks: window.__gc.closeup(), window.__gc.avatar()
window.__gc = {
  avatar: () => avatar, world,
  closeup: (dist = 1.0, drop = 0.12) => {
    const head = avatar.bones.head.getWorldPosition(new world.camera.position.constructor());
    world.camera.position.set(head.x - 0.25, head.y - drop * 0.5, head.z + dist);
    world.camera.lookAt(head.x, head.y - drop, head.z); world.camera.fov = 30; world.camera.updateProjectionMatrix();
  },
  setTeacher: (id) => setTeacher(teachers.find((t) => t.id === id)),
};

// ----------------------------------------------------------- render loop
function frame() {
  avatar && avatar.update();
  board.render();
  world.renderer.render(world.scene, world.camera);
  requestAnimationFrame(frame);
}
frame();
