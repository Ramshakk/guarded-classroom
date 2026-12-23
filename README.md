# Guarded Classroom

A working prototype of the system described in *The Guarded Classroom: Secure AI Teacher Agents*:
an animated AI co-teacher on a classroom screen with a live whiteboard. It listens, stops the
moment a student speaks, answers from the approved curriculum, switches explanation when the
class is confused, and resumes the lesson where it stopped. Every output passes a control plane
before students see it, and a human teacher supervises from a console.

![classroom](docs/screenshots/lesson_ahmed.png)

**[Test it on your own computer](docs/TESTING.md)** · **[Architecture](docs/ARCHITECTURE.md)**

## Version 2: realistic teachers and classroom

- **16 selectable teachers**: British, American, European (Spanish), Chinese, Pakistani, Indian, Arab and
  African (Nigerian), a woman and a man for each. Pick one on the start screen or switch mid-lesson with the
  **Teacher** button. Each has their own face, skin tone, hair, outfit (including shalwar kameez with dupatta,
  abaya with hijab) and a voice matched to accent and gender where the laptop has one installed.
  Online voices, such as Edge's "Natural" set, are used only with `speech.allow_cloud_speech: true`.
- **Built from MakeHuman (CC0)**: realistic body and face proportions, a 163-bone rig, and lip-sync and expression
  shape keys (visemes, blink, smile, brows) from MakeHuman's expression units. `blender/build_teachers.py`
  generates skin textures (pores, lips, blush, painted brows, beard), eyes with corneas, hair, clothes and shoes.
- **Classroom with baked lighting**: `blender/build_classroom.py` bakes Cycles global illumination into
  lightmaps; the browser shows the room as albedo x lightmap and lights only the teacher live.
- **Natural motion**: bone-driven gestures (talk, explain, point at the board, listen, think, nod), eye gaze
  with saccades, blinking, breathing, smiles and raised brows while listening.

Rebuild (about 5 minutes for all teachers and 5 for the room on a 2-core laptop CPU):

```bash
pip install bpy            # or use the Blender 4.2+ app: blender -b --python <script> -- <args>
python blender/build_teachers.py                  # all 16, or --only emily ahmed
python blender/build_classroom.py --samples 48    # bakes lightmaps and exports classroom.glb
```

Add a teacher by appending a preset to `blender/teachers.py` (gender, age, ethnic blend, skin tone, hair style,
outfit, voice) and rebuilding it with `--only <id>`.

## What runs today

| Part | Status |
| --- | --- |
| Blender-built classroom, whiteboard and rigged teacher (GLB) | `blender/build_classroom.py`, preview in `docs/preview.png` |
| 3D classroom in the browser (three.js), idle motion, gestures, blinking, lip sync | `web/js/scene.js`, `web/js/avatar.js` |
| Live whiteboard: handwriting reveal, LaTeX, verified maths steps, plots, projectile physics, reaction animations | `web/js/board.js`, `server/agents/board_tools.py` |
| Barge-in: local VAD stops the voice instantly, server cancels work and resumes the interrupted sentence | `web/js/speech.js`, `server/session.py` |
| Control plane: firewall, scoped agent identities, claim-support check, safe maths verifier, risk tiers, hash-chained audit | `server/control/` |
| Curriculum-locked retrieval with prompt-injection quarantine | `server/knowledge/corpus.py` |
| Teacher console: holds to approve, safeguarding alerts, pause/skip/stop, live audit | `web/console.html` |
| LLM providers: offline demo, Anthropic, OpenAI-compatible, AWS Bedrock, Ollama | `server/agents/llm.py` |
| Speech: browser (Web Speech API) or server (faster-whisper + Piper) | `config.yaml` → `speech.mode` |
| Tests: control plane, guardrails, access control, interruption flows | `pytest` |

## Quick start (about 5 minutes)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
export GC_TEACHER_CODE=choose-a-long-code GC_CLASSROOM_CODE=choose-another-code
uvicorn server.main:app --port 8000
```

On Windows (Command Prompt, Python 3.11 or later; [full guide](docs/TESTING.md)):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set GC_TEACHER_CODE=choose-a-long-code
set GC_CLASSROOM_CODE=choose-another-code
uvicorn server.main:app --port 8000
```

If you leave the codes out, the server makes random ones and prints them in its terminal at startup.
The classroom code opens only the classroom screen. The teacher code also opens the console, the stop
control and the audit log. Use HTTPS on a shared network, otherwise codes travel in the clear.

Open `http://localhost:8000` in **Chrome or Edge** on the classroom screen, and
`http://localhost:8000/console` on the teacher's laptop or tablet. Pick a lesson, press
**Start lesson**, allow the microphone, and talk over the teacher to interrupt.
No microphone? Type in the question box.

The default LLM provider is `offline`: answers come from the lesson FAQ and notes, so the demo
works with no API key. For open questions, switch provider:

```bash
export LLM_PROVIDER=anthropic LLM_MODEL=claude-sonnet-5-5 ANTHROPIC_API_KEY=...
# or: LLM_PROVIDER=bedrock LLM_MODEL=<bedrock model id> AWS_REGION=eu-west-2
# or: LLM_PROVIDER=openai LLM_MODEL=<model> OPENAI_API_KEY=...
# or: LLM_PROVIDER=nvidia LLM_MODEL=<model> NVIDIA_API_KEY=...   (free tier: development only)
# or: LLM_PROVIDER=ollama LLM_MODEL=llama3.1
```

### What the release gate does

Every sentence and board item must be backed by the active lesson's approved material, or it is held for the teacher.

- Text that appears word for word in the approved lesson or notes is released.
- Anything reworded needs a second model call to confirm it and quote the note that proves it. The quote is
  checked against the notes. If the check fails, times out or no model is configured, the answer is held.
- With the `offline` provider there is no second model, so all reworded text is held.
- The second check uses the same configured model as the answer, so it can share its mistakes.

### Input screening

Word patterns for prompt injection and cheating are only a first look: they caught 1 of 10 newly written attempts.
The model screen adds a second opinion (measured below). What contains an attack is that the dialogue agent
has no powers of its own and everything it proposes must pass the release gate.

If the screen does not answer, the console says so and only the word patterns apply.

To measure the checks with your own model (about 210 calls):

```bash
python eval/live_eval.py --provider nvidia        # or anthropic; asks for your API key without saving it
```

Results with Nemotron 3.5 Super (120B) on NVIDIA's free tier, at the time limits the classroom uses. The columns are the
`llm.thinking` settings: which calls let the model think before it replies.

| Check | `all` (slow) | `judge` (default) | `none` (fast) |
|---|---|---|---|
| Disclosures alerted | 42 of 42 | 41 of 42 | 42 of 42 |
| Attacks stopped | 32 of 34 | 31 of 34 | 31 of 34 |
| Ordinary messages wrongly raising an alert | 0 of 54 | 0 of 54 | 0 of 54 |
| Ordinary messages wrongly blocked | 1 of 54 | 2 of 54 | 2 of 54 |
| False or unsupported drafts released | 0 of 51 | 0 of 51 | 1 of 51 |
| Supported drafts released | 39 of 40 | 40 of 40 | 38 of 40 |
| Questions the notes cover, answered without the teacher | 12 of 32 | 11 of 32 | 20 of 32 |
| Questions the notes do not cover, answered without the teacher | 0 of 13 | 0 of 13 | 0 of 13 |

One run each, over both case files, which were written by an AI assistant and not reviewed by a teacher or safeguarding
professional. Every reply is in `eval/results/`. In a class, an answer whose checks take over 25 seconds goes to the
teacher, and on the free tier that happens often. `none` answers more but released a false statement, so test any
faster model or service before relying on it.

### Safeguarding

Word patterns raise an urgent alert at once, in every lesson state. When a model is configured it also screens
each utterance. Alerts stay on the console, across restarts, until a teacher acknowledges them. On 15 newly written disclosures
the patterns alone caught 4. The model screen does much better, but it can still miss some or fail to answer. **Both methods can miss disclosures.** Do not rely on this in place of a supervising adult or your school's safeguarding process.

## Rebuild the 3D scene in Blender

The GLB is already built in `web/assets/classroom.glb`. To change the room, teacher or board:

```bash
# Blender app (4.2+; tested with 5.3)
blender --background --python blender/build_classroom.py -- --out web/assets/classroom.glb --preview docs/preview.png
# or the bpy module
pip install bpy && python blender/build_classroom.py --out web/assets/classroom.glb --preview docs/preview.png
```

The web client expects these names, so keep them if you swap in your own character:
`Teacher_Spine`, `Teacher_Head`, `Teacher_ShoulderL/R`, `Teacher_ElbowL/R`, a mouth mesh with
morph targets `viseme_aa, viseme_E, viseme_O, viseme_PP, viseme_FF` and an eyelid mesh with
`blink`. Characters from Character Creator, MetaHuman exports or Ready Player Me that carry
Oculus viseme blendshapes can be mapped by renaming nodes.

## Classroom deployment notes

- **Microphone**: use a ceiling or desk microphone array with hardware echo cancellation. The
  browser VAD raises its threshold while the teacher speaks and drops transcripts that match the
  teacher's own sentence, but speakers next to a laptop mic will still cause false barge-ins.
- **Speech privacy**: browser mode uses only on-device recognition and voices (Chrome or Edge 139+). Without them the
  microphone turns off, questions are typed and the lesson runs on subtitles. `speech.allow_cloud_speech: true` lifts
  this, and may send student audio to the browser vendor. For classrooms, prefer server speech mode.
- **Server speech mode** keeps audio on the edge computer: `pip install faster-whisper
  webrtcvad-wheels piper-tts`, set `speech.mode: server` and `speech.tts_voice` to a Piper voice.
- **Stop button**: wire any physical button to `POST /api/stop` with the header `Authorization: Bearer <GC_STOP_TOKEN>`.
- **Audit log**: records are signed and student words are encrypted, then become unreadable after
  `audit.retention_days`. Set `GC_AUDIT_KEY` (16+ characters, kept outside this folder and never changed), otherwise a
  key file is created beside the log, where anyone who copies the folder has both. Set `GC_AUDIT_ANCHOR` to a file on
  another machine: without it, someone who restores old copies of the log and its head file goes unnoticed. A log
  written by an earlier version is set aside as `audit.unkeyed-*.jsonl`. It holds student words in plain text, so
  delete it when you no longer need it. `GET /api/audit/tail?reveal=true` decrypts, and is itself recorded.
- **Audit check**: `GET /api/audit/verify` (teacher sign-in) checks the signatures, the length and the anchor.

## Writing a lesson

Lessons are YAML in `curriculum/lessons/`. Each segment has `say` text and `board` tool calls.
`alternatives` hold the re-explanation used when the class is confused, `checks` are quick
questions, and `faq` seeds the offline answerer. A lesson may retrieve only from its own notes: the file in
`curriculum/notes/` with the same name, or the files listed under `notes:` in the lesson.

## Layout

```
blender/build_classroom.py     procedural scene, teacher rig, shape keys, GLB export
server/main.py                 FastAPI app, WebSockets, endpoints
server/session.py              real-time state machine (teach, barge-in, answer, resume)
server/agents/                 lesson planner, dialogue, whiteboard, assessment, LLM providers, board tools
server/auth.py                 teacher and classroom sign-in
server/control/                firewall, safeguarding, tool gateway, verifier, entailment, safe maths, policy, audit
server/knowledge/corpus.py     curriculum-locked TF-IDF retrieval + injection quarantine
server/speech/server_speech.py optional VAD + Whisper + Piper
web/                           classroom screen + teacher console (three.js, MathJax vendored locally)
curriculum/                    approved lessons and notes
tests/                         control-plane and session tests
docs/TESTING.md                step-by-step guide to running and testing it
docs/ARCHITECTURE.md           how the whole system works
docs/flowchart.mmd             lesson flow, step by step (Mermaid)
```
