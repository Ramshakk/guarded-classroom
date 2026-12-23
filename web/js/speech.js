// Speech I/O for the classroom screen.
//
// Barge-in is decided locally, in the browser, so the teacher stops talking
// within one audio frame of a student speaking (no network round trip):
//   1. a WebAudio voice-activity detector watches the microphone level;
//   2. sustained voice for min_voiced_ms -> stop the teacher's audio at once,
//      then tell the server {"type": "barge_in"};
//   3. the transcript (Web Speech API, or server ASR) follows as an utterance.
// While the teacher speaks the VAD threshold is raised and transcripts that
// match the teacher's own sentence are dropped (speaker echo).
//
// Privacy: browsers often send recognition audio, and text for "online" voices,
// to a cloud service. Unless allow_cloud_speech is set, only on-device
// recognition and on-device voices are used. If the browser has none, the mic
// transcript is off (the text box still works) and the lesson runs on subtitles.

export class Speech {
  constructor({ onBargeIn, onUtterance, onInterim, onSpeechDone, onMicStatus, avatar, config, sendAudio }) {
    this.cb = { onBargeIn, onUtterance, onInterim, onSpeechDone, onMicStatus, sendAudio };
    this.avatar = avatar;
    this.cfg = Object.assign({ threshold_db: -42, threshold_db_while_talking: -30, min_voiced_ms: 220 },
                             config.vad || {});
    this.allowCloud = config.allow_cloud_speech === true;
    this.mode = config.speech_mode || "browser";
    this.echoGuard = config.echo_guard !== false;
    this.current = null;          // {id, text}
    this.cancelled = new Set();
    this.micOn = false;
    this.voicedMs = 0;
    this.voice = null;
    this.audioEl = new Audio();
    this._pickVoice();
    speechSynthesis.onvoiceschanged = () => this._pickVoice();
  }

  // Pick the installed voice that best matches the teacher's accent and gender.
  setTeacherVoice(pref) {
    this.voicePref = pref || this.voicePref || { langs: ["en-GB"], gender: "female" };
    this._pickVoice();
  }

  _pickVoice() {
    const voices = speechSynthesis.getVoices().filter((v) => this.allowCloud || v.localService);
    if (!voices.length) { this.voice = null; return; }
    const pref = this.voicePref || { langs: ["en-GB"], gender: "female" };
    const FEMALE = /female|woman|sonia|libby|maisie|jenny|aria|michelle|ana\b|emma|ava|neerja|swara|ezinne|leah|clara|natasha|hannah|yan\b|luna|zira|hazel|susan|heera|samantha|karen|moira|tessa|veena|fiona|serena|victoria|kathy|salma|uzma|fatima|hala|zariyah|amira|xiaoxiao|rosa|elena|abigail|nancy|sara|olivia|bella|libby|joanna|kimberly|ivy|kendra|amy|emily|isla|nia|asilia|imani|thandi|leni|mia|kajal|aditi|raveena/i;
    const MALE = /\bmale|\bman\b|ryan|thomas|guy|davis|andrew|brian|christopher|eric|roger|steffan|prabhat|abeo|luke|william|\bsam\b|wayne|connor|mitchell|liam|daniel|alex\b|fred|rishi|aaron|arthur|oliver|george|david|mark|ravi|salman|asad|hamed|omar|yunjian|yunxi|alvaro|jorge|jason|tony|steve|matthew|joey|justin|kevin|brandon|elliot|chilemba|ken\b|kunal|madhur/i;
    const want = pref.gender === "male" ? MALE : FEMALE, avoid = pref.gender === "male" ? FEMALE : MALE;
    let best = null, bestScore = -1;
    for (const v of voices) {
      const lang = v.lang.replace("_", "-");
      let score = 0;
      const li = pref.langs.findIndex((l) => lang.toLowerCase() === l.toLowerCase());
      const lp = pref.langs.findIndex((l) => lang.toLowerCase().startsWith(l.split("-")[0].toLowerCase()));
      if (li >= 0) score += 100 - li * 10;
      else if (lp >= 0 && lang.toLowerCase().startsWith("en")) score += 20;
      else continue;
      if (want.test(v.name)) score += 30;
      if (avoid.test(v.name)) score -= 40;
      if (/natural|neural|online|premium|enhanced/i.test(v.name)) score += 15;
      if (score > bestScore) { bestScore = score; best = v; }
    }
    this.voice = best || voices.find((v) => /^en/i.test(v.lang)) || null;
    // if only an opposite-gender voice exists, shift the pitch a little
    this.pitch = best && avoid.test(best.name) ? (pref.gender === "male" ? 0.75 : 1.25) : 1.0;
  }

  get teacherTalking() { return !!this.current; }

  // ----------------------------------------------------------- microphone
  async startMic() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    this.ctx = new AudioContext();
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    src.connect(this.analyser);
    this.buf = new Float32Array(this.analyser.fftSize);
    this.micOn = true;
    this._vadLoop();
    if (this.mode === "server") await this._startPcmStream(src);
    else await this._startRecognition();
  }

  setMic(on) {
    this.micOn = on;
    this.stream?.getAudioTracks().forEach((t) => (t.enabled = on));
    if (this.rec) { try { on ? this.rec.start() : this.rec.stop(); } catch (_) {} }
  }

  _vadLoop() {
    let last = performance.now();
    const tick = () => {
      const now = performance.now(), dt = now - last; last = now;
      if (this.micOn && this.analyser) {
        this.analyser.getFloatTimeDomainData(this.buf);
        let s = 0; for (let i = 0; i < this.buf.length; i++) s += this.buf[i] * this.buf[i];
        const db = 10 * Math.log10(s / this.buf.length + 1e-12);
        const thr = this.teacherTalking ? this.cfg.threshold_db_while_talking : this.cfg.threshold_db;
        this.voicedMs = db > thr ? this.voicedMs + dt : Math.max(0, this.voicedMs - dt * 2);
        if (this.voicedMs >= this.cfg.min_voiced_ms && this.teacherTalking) this.bargeIn("vad");
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // Some browser builds crash the whole page inside the on-device speech check, which no try/catch can stop.
  // A marker left behind by an earlier check means that happened, so skip speech instead of crashing again.
  async _guardedLocalLanguage(SR) {
    const KEY = "gc_speech_check";
    try {
      if (localStorage.getItem(KEY)) return null;
      localStorage.setItem(KEY, "running");
    } catch (_) {}
    // closing or reloading the page mid-check is not a crash
    const clear = () => { try { localStorage.removeItem(KEY); } catch (_) {} };
    addEventListener("pagehide", clear, { once: true });
    try { return await this._localLanguage(SR); } finally { clear(); removeEventListener("pagehide", clear); }
  }

  // On-device recognition for one of these languages, downloading its language pack if needed.
  async _localLanguage(SR) {
    if (!SR.available || !("processLocally" in SR.prototype)) return null;
    const timeLimit = (p, ms) => Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error("timed out")), ms))]);
    const pending = [];
    for (const lang of ["en-GB", "en-US"]) {
      try {
        const state = await timeLimit(SR.available({ langs: [lang], processLocally: true }), 5000);
        if (state === "available") return lang;
        if (state !== "unavailable") pending.push(lang);
      } catch (e) { console.warn("on-device speech check failed:", e); }
    }
    for (const lang of pending) {
      try {
        this.cb.onMicStatus?.("Downloading on-device speech…");
        if (await timeLimit(SR.install({ langs: [lang], processLocally: true }), 90000)) return lang;
      } catch (e) { console.warn("on-device speech install failed:", e); }
    }
    return null;
  }

  async _startRecognition() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const lang = SR && (await this._guardedLocalLanguage(SR));
    if (!SR || (!lang && !this.allowCloud)) {
      // No transcript means a barge-in could never be answered, so switch the microphone off altogether.
      this.stream.getTracks().forEach((t) => t.stop());
      this.micOn = false; this.recFatal = true;
      this.cb.onMicStatus?.("No on-device speech recognition in this browser: type questions instead", true);
      return;
    }
    const rec = new SR();
    rec.lang = lang || "en-GB";
    if (lang) rec.processLocally = true;
    this.cb.onMicStatus?.("");
    rec.continuous = true;
    rec.interimResults = true;
    rec.onresult = (e) => {
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const text = e.results[i][0].transcript.trim();
        if (!text || this._isEcho(text)) continue;
        if (e.results[i].isFinal) {
          this.cb.onUtterance(text);
        } else {
          this.cb.onInterim?.(text);
          if (this.teacherTalking && text.split(" ").length >= 2) this.bargeIn("asr");
        }
      }
    };
    rec.onend = () => { if (this.micOn && !this.recFatal) { try { rec.start(); } catch (_) {} } };
    rec.onerror = (e) => {
      if (["audio-capture", "not-allowed", "service-not-allowed"].includes(e.error)) {
        this.recFatal = true; this.micOn = false;
        this.cb.onMicStatus?.("Speech recognition is unavailable: type questions instead", true);          // no microphone or permission: stop retrying, the text box still works
        console.warn("speech recognition unavailable:", e.error);
      } else if (e.error !== "no-speech" && e.error !== "aborted") console.warn("speech recognition:", e.error);
    };
    rec.start();
    this.rec = rec;
  }

  async _startPcmStream(src) {
    // 16 kHz mono PCM16 frames to the server (server VAD + Whisper)
    const workletCode = `
      class Down extends AudioWorkletProcessor {
        constructor() { super(); this.ratio = sampleRate / 16000; this.acc = []; }
        process(inputs) {
          const ch = inputs[0][0]; if (!ch) return true;
          for (let i = 0; i < ch.length; i += this.ratio) this.acc.push(ch[Math.floor(i)]);
          if (this.acc.length >= 480) {
            const out = new Int16Array(this.acc.length);
            for (let i = 0; i < out.length; i++) out[i] = Math.max(-1, Math.min(1, this.acc[i])) * 32767;
            this.port.postMessage(out.buffer, [out.buffer]); this.acc = [];
          }
          return true;
        }
      }
      registerProcessor("down", Down);`;
    const url = URL.createObjectURL(new Blob([workletCode], { type: "application/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(this.ctx, "down");
    node.port.onmessage = (e) => { if (this.micOn) this.cb.sendAudio(e.data); };
    src.connect(node);
  }

  _isEcho(text) {
    if (!this.echoGuard || !this.current) return false;
    const a = new Set(this.current.text.toLowerCase().match(/[a-z']+/g) || []);
    const b = text.toLowerCase().match(/[a-z']+/g) || [];
    if (b.length < 2) return false;
    const hit = b.filter((w) => a.has(w)).length / b.length;
    return hit > 0.7;
  }

  // ----------------------------------------------------------- teacher voice
  speak(item) {
    this.stop(false);
    this.current = { id: item.id, text: item.text };
    const done = () => {
      if (this.current && this.current.id === item.id) {
        this.current = null;
        this.avatar.stopSpeaking();
        if (!this.cancelled.has(item.id)) this.cb.onSpeechDone(item.id);
      }
    };
    if (item.audio_b64) {                       // server TTS with viseme timeline
      this.audioEl.src = `data:${item.mime};base64,${item.audio_b64}`;
      this.audioEl.onended = done;
      this.audioEl.play().then(() => this.avatar.playVisemes(item.visemes || [], item.duration || 2))
        .catch(() => this._subtitleOnly(item, done));
      return;
    }
    if (!this.voice) { this._subtitleOnly(item, done); return; }
    const u = new SpeechSynthesisUtterance(item.text);
    u.voice = this.voice;
    u.rate = 0.97; u.pitch = this.pitch || 1.0;
    u.onstart = () => this.avatar.playText(item.text);
    u.onboundary = (e) => { if (e.name === "word") this.avatar.syncWord(item.text, e.charIndex); };
    u.onend = done;
    u.onerror = () => { if (this.current?.id === item.id) this._subtitleOnly(item, done); };
    speechSynthesis.speak(u);
    // Chrome sometimes never fires onend; guard with a generous timeout
    const guard = setTimeout(() => { if (this.current?.id === item.id && !this.silentTimer && !speechSynthesis.speaking) done(); },
                             Math.max(4000, item.text.length * 110));
    u.addEventListener("end", () => clearTimeout(guard));
  }

  // No usable voice: keep the subtitle up for as long as saying it would take, so the lesson keeps its pace.
  _subtitleOnly(item, done) {
    clearTimeout(this.silentTimer);
    this.avatar.playText(item.text);
    this.silentTimer = setTimeout(() => { this.silentTimer = null; done(); }, Math.max(1500, item.text.length * 70));
  }

  stop(markCancelled = true) {
    clearTimeout(this.silentTimer); this.silentTimer = null;
    if (this.current && markCancelled) this.cancelled.add(this.current.id);
    this.current = null;
    speechSynthesis.cancel();
    this.audioEl.pause();
    this.avatar.stopSpeaking();
  }

  bargeIn(source) {
    if (!this.teacherTalking) return;
    this.stop(true);                 // silence first, then tell the server
    this.voicedMs = 0;
    this.cb.onBargeIn(source);
  }
}
