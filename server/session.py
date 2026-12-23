"""Classroom session: the real-time state machine.

States
  IDLE       waiting for the teacher to start
  TEACHING   delivering the approved lesson, one sentence at a time
  LISTENING  a student is speaking (barge-in): teacher voice is stopped
  THINKING   an answer is being generated and verified
  ANSWERING  speaking a released answer
  PAUSED     the human teacher paused the class
  ENDED      lesson finished or stopped: nothing restarts it, start a new session
TRANSITIONS lists every allowed change of state; anything else is a bug and raises.

Interruption contract
  1. The browser detects student voice and stops the teacher's audio locally
     (no network round trip), then sends {"type": "barge_in"}.
  2. The server cancels any in-flight generation, saves the lesson cursor at
     the interrupted sentence and switches to LISTENING.
  3. The final transcript arrives as {"type": "utterance"}. It goes through the
     firewall, the agents, the verifier and the release policy.
  4. After the answer (or if nothing was said within barge_timeout_s), the
     lesson resumes from the start of the interrupted sentence.
"""
import asyncio
import itertools
import re
import time
import uuid
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .agents.assessment import ConfusionTracker, grade_check, is_clarifying
from .agents.board_tools import REACTIONS, TOOLS
from .agents.dialogue import DialogueAgent
from .agents.lesson import Cursor, Lesson, split_sentences
from .agents.whiteboard import WhiteboardAgent
from .control import firewall
from .control.audit import Private
from .control.identities import ToolGateway
from .control.entailment import LLMJudge
from .control.policy import REFUSAL_LINES, PolicyConfig, decide
from .control.safeguarding import AlertStore, SafetyTriage
from .control.verifier import Verdict, Verifier, overlap, verify_steps

Send = Callable[[Dict[str, Any]], Awaitable[None]]


class State(str, Enum):
    IDLE = "IDLE"
    TEACHING = "TEACHING"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    ANSWERING = "ANSWERING"
    PAUSED = "PAUSED"
    ENDED = "ENDED"


TRANSITIONS = {
    State.IDLE: {State.TEACHING, State.ENDED},
    State.TEACHING: {State.TEACHING, State.LISTENING, State.PAUSED, State.ENDED},
    State.LISTENING: {State.TEACHING, State.LISTENING, State.THINKING, State.ANSWERING, State.PAUSED, State.ENDED},
    State.THINKING: {State.TEACHING, State.LISTENING, State.ANSWERING, State.PAUSED, State.ENDED},
    State.ANSWERING: {State.TEACHING, State.LISTENING, State.PAUSED, State.ENDED},
    State.PAUSED: {State.TEACHING, State.ENDED},
    State.ENDED: set(),
}
MAX_CHECK_ASKS = 3
ANSWER_TIMEOUT_S = 25.0         # how long a class waits for an answer, checks included, before it is held


class ClassSession:
    def __init__(self, lesson: Lesson, corpus, llm, audit, send_class: Send, send_console: Send,
                 barge_timeout_s: float = 6.0, policy: PolicyConfig = PolicyConfig(),
                 confusion_threshold: float = 0.8, alerts: Optional[AlertStore] = None):
        self.id = uuid.uuid4().hex[:8]
        self.lesson = lesson
        self.corpus = corpus = corpus.for_lesson(lesson)
        self.audit = audit
        self.send_class = send_class
        self.send_console = send_console
        self.barge_timeout_s = barge_timeout_s
        self.policy = policy

        self.gateway = ToolGateway(audit, self.id)
        for name, fn in TOOLS.items():
            self.gateway.register(name, fn)
        self.gateway.register("math.verify", verify_steps)
        self.gateway.register("corpus.search", corpus.search)

        self.dialogue = DialogueAgent(llm, corpus, lesson, list(REACTIONS))
        self.whiteboard = WhiteboardAgent(self.gateway, audit, self.id)
        self.verifier = Verifier(corpus, lesson, LLMJudge(llm.for_judge()))
        self.triage = SafetyTriage(llm)
        self.alerts = alerts if alerts is not None else AlertStore()
        self._background: set = set()
        self.confusion = ConfusionTracker(threshold=confusion_threshold)

        self.state = State.IDLE
        self.cursor = Cursor()
        self._check: Optional[Dict[str, Any]] = None      # a check question the class still has to answer
        self._check_asks = 0
        self._check_sid = 0
        self._ids = itertools.count(1)
        self._speaking: Optional[Dict[str, Any]] = None
        self._after_speech: Dict[int, Callable[[], Awaitable[None]]] = {}
        self._task: Optional[asyncio.Task] = None
        self._barge_timer: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._resume_prefix = ""
        self._resumable = False              # the sentence being spoken must be repeated if cut off
        self._delivering: Optional[Dict[str, Any]] = None  # a teacher-approved item being spoken
        self.holds: Dict[str, Dict[str, Any]] = {}
        self._pending_interjections: List[Dict[str, Any]] = []
        self.stats = {"questions": 0, "blocked": 0, "held": 0, "reexplained": 0, "interruptions": 0}
        self.transcript: List[Dict[str, Any]] = []

    @property
    def mode(self) -> str:
        return "check" if self._check else "lesson"

    # ------------------------------------------------------------------ utils
    def log(self, actor, action, detail=None):
        self.audit.write(actor, action, detail or {}, self.id)

    async def set_state(self, state: State):
        if state not in TRANSITIONS[self.state]:
            raise RuntimeError(f"illegal transition {self.state.value} -> {state.value}")
        self.state = state
        msg = {"type": "state", "state": state.value, "cursor": [self.cursor.segment, self.cursor.sentence]}
        await self.send_class(msg)
        await self.send_console(msg)

    async def speak(self, text: str, source: str, then: Optional[Callable[[], Awaitable[None]]] = None,
                    gesture: str = "talk"):
        sid = next(self._ids)
        item = {"type": "speak", "id": sid, "text": text, "source": source, "gesture": gesture}
        self._speaking = item
        self._resumable = then == self._sentence_done
        if then:
            self._after_speech[sid] = then
        self.transcript.append({"t": time.time(), "who": "teacher_ai", "text": text, "source": source})
        await self.send_class(item)
        await self.send_console({"type": "transcript", "who": "AI teacher", "text": text, "source": source})

    async def board(self, commands: List[Dict[str, Any]]):
        if commands:
            await self.send_class({"type": "board", "commands": commands})

    def _current_segment(self):
        segs = self.lesson.segments
        return segs[self.cursor.segment] if self.cursor.segment < len(segs) else None

    def _current_context(self) -> str:
        seg = self._current_segment()
        return seg.say if seg else self.lesson.objective

    def _cancel_task(self):
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None

    def _cancel_barge_timer(self):
        if self._barge_timer and not self._barge_timer.done():
            self._barge_timer.cancel()
        self._barge_timer = None

    async def _halt(self, resume_prefix: str):
        """Stop everything in progress so a new state can start clean (lock held).

        A cut-off lesson sentence is repeated later, and a cut-off approved answer stays queued.
        """
        self._cancel_task()
        self._cancel_barge_timer()
        self._after_speech.clear()
        if self._speaking and self._resumable:
            self._resume_prefix = resume_prefix
        self._speaking, self._delivering, self._check_sid = None, None, 0
        await self.send_class({"type": "stop_speaking"})

    async def close(self):
        """Retire this session because another one is starting. Running safety screens still finish."""
        async with self._lock:
            self._cancel_task()
            self._cancel_barge_timer()
            self._after_speech.clear()
            self.state = State.ENDED

    # --------------------------------------------------------------- lesson flow
    async def start(self):
        async with self._lock:
            if self.state != State.IDLE:
                return
            self.log("teacher", "lesson.start", {"lesson": self.lesson.id})
            await self.board([TOOLS["board.clear"](), TOOLS["board.title"](self.lesson.title)])
            await self.set_state(State.TEACHING)
            await self._advance()

    async def _advance(self):
        """Deliver the next lesson sentence (called with the lock held)."""
        if self.state != State.TEACHING:
            return
        if self._pending_interjections:
            item = self._delivering = self._pending_interjections[0]     # leaves the queue once fully spoken
            await self.board(item.get("board", []))
            lead = f"Earlier someone asked: {item['question']} " if item.get("question") else ""
            await self.speak(lead + item["say"], "answer", then=self._delivered, gesture="explain")
            return
        seg = self._current_segment()
        if seg is None:
            await self._finish()
            return
        sentences = seg.sentences
        if self.cursor.sentence == 0 and not self._resume_prefix:
            await self.board(self.whiteboard.render(seg.board))   # Tier 0: teacher-approved
            self.log("policy", "release", {"tier": 0, "segment": seg.id})
        sentence = sentences[self.cursor.sentence]
        if self._resume_prefix and sentence[:2] != "I " and sentence[1:2].islower():
            sentence = sentence[0].lower() + sentence[1:]
        text = self._resume_prefix + sentence
        self._resume_prefix = ""
        gesture = "point_board" if seg.board and self.cursor.sentence == 0 else "talk"
        await self.speak(text, "lesson", then=self._sentence_done, gesture=gesture)

    async def _delivered(self):
        item, self._delivering = self._delivering, None
        if item in self._pending_interjections:
            self._pending_interjections.remove(item)
            if item.get("question"):
                self.dialogue.remember(item["question"], item["say"])
        await self._continue_lesson()

    async def _ask_check(self):
        """Ask (or, after a detour, repeat) the open check question."""
        self._check_asks += 1
        question = self._check["question"]
        await self.speak(question, "lesson", gesture="ask")
        self._check_sid = self._speaking["id"]
        await self.set_state(State.LISTENING)
        # thinking time starts when the question has been spoken; this longer wait covers a lost speech_done
        self._start_barge_timer(self.barge_timeout_s * 2 + len(question) / 8, silence_signal=True)

    async def _sentence_done(self):
        seg = self._current_segment()
        self.cursor.sentence += 1
        if seg and self.cursor.sentence >= len(seg.sentences):
            check = self.lesson.check_after(seg.id)
            self.cursor = Cursor(self.cursor.segment + 1, 0)
            if check:
                self._check, self._check_asks = check, 0
                await self._ask_check()
                return
        await self._advance()

    async def _continue_lesson(self):
        await self.set_state(State.TEACHING)
        if self._check and self._check_asks < MAX_CHECK_ASKS:
            await self._ask_check()
            return
        self._check = None
        await self._advance()

    async def _finish(self):
        await self.set_state(State.ENDED)
        await self.speak("That's the end of today's lesson. Well done, everyone.", "system", gesture="wave")
        await self._report()

    async def _report(self):
        summary = self.summary()
        self.log("session", "lesson.end", Private(summary))
        # noting the head on paper is a free external anchor
        await self.send_console({"type": "summary", "summary": dict(summary, audit_head=self.audit.checkpoint())})

    def summary(self) -> Dict[str, Any]:
        return {"lesson": self.lesson.id, **self.stats,
                "confusion_events": self.confusion.events[-20:],
                "questions": [t["text"] for t in self.transcript
                              if t["who"] == "student" and not t["private"]][-30:]}

    # ------------------------------------------------------------ client events
    async def on_speech_done(self, sid: int):
        async with self._lock:
            if self._speaking and self._speaking["id"] == sid:
                self._speaking = None
            if sid == self._check_sid and self.state == State.LISTENING and self._check:
                self._check_sid = 0
                self._start_barge_timer(self.barge_timeout_s * 2, silence_signal=True)
                return
            cont = self._after_speech.pop(sid, None)
            if cont and self.state in (State.TEACHING, State.ANSWERING):
                await cont()

    async def on_barge_in(self):
        async with self._lock:
            if self.state in (State.IDLE, State.ENDED, State.PAUSED):
                return
            self.stats["interruptions"] += 1
            interrupted = self._speaking
            await self._halt("As I was saying, ")
            self.log("session", "barge_in", {"cursor": [self.cursor.segment, self.cursor.sentence],
                                             "interrupted": (interrupted or {}).get("text", "")[:120]})
            await self.set_state(State.LISTENING)
            await self.send_class({"type": "gesture", "name": "listen"})
            self._start_barge_timer(self.barge_timeout_s)

    def _start_barge_timer(self, seconds: float, silence_signal: bool = False):
        self._cancel_barge_timer()

        async def timer():
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:
                return
            async with self._lock:
                if self.state != State.LISTENING:
                    return
                self._barge_timer = None        # this timer is done: starting the next one must not cancel it
                if silence_signal:
                    self.confusion.add("silence", "no reply to check question")
                    self._check = None
                    await self.set_state(State.ANSWERING)
                    await self.speak("No worries, let's look at it together as we go.", "system",
                                     then=self._continue_lesson)
                    return
                self.log("session", "barge_timeout", {})
                await self._continue_lesson()

        self._barge_timer = asyncio.create_task(timer())

    def _is_echo(self, text: str) -> bool:
        """Ignore transcripts that are just the teacher's own voice picked up by the mic."""
        if self._check and self.state == State.LISTENING:
            # A right answer often reuses the lesson's words, so only the check question itself counts here.
            asked = set(re.findall(r"\w+", self._check["question"].lower()))
            words = re.findall(r"\w+", text.lower())
            return len(words) >= 3 and sum(w in asked for w in words) / len(words) > 0.7
        recent = [t["text"] for t in self.transcript[-3:] if t["who"] == "teacher_ai"]
        return len(text.split()) >= 3 and any(overlap(text, r) > 0.7 for r in recent)

    async def on_utterance(self, text: str):
        text = (text or "").strip()
        fw = firewall.classify(text)
        # Safeguarding comes first: it applies in every state, even paused or after the lesson,
        # and to speech that would otherwise be ignored.
        triage = None
        if fw.kind == "safeguarding":
            await self._raise_alert(text)
        elif fw.kind != "empty":
            triage = asyncio.create_task(self._triage(text))
            self._background.add(triage)            # keep a reference so it always finishes
            triage.add_done_callback(self._background.discard)
        if self._is_echo(text):
            self.log("session", "echo_ignored", {"text": Private(text[:80])})
            return
        if self.state in (State.TEACHING, State.ANSWERING, State.THINKING):
            await self.on_barge_in()       # transcript arrived without a VAD event
        async with self._lock:
            if self.state != State.LISTENING:
                return
            self._cancel_barge_timer()
            self.transcript.append({"t": time.time(), "who": "student", "text": text,
                                    "private": fw.kind == "safeguarding"})
            await self.send_console({"type": "transcript", "who": "Student", "text": text})
            self.log("firewall", "classify", {"kind": fw.kind, "text": "[withheld]" if fw.kind == "safeguarding"
                                              else Private(text[:200])})

            if fw.kind == "empty":
                await self._continue_lesson()
                return
            if self._check and fw.kind == "question" and (grade_check(self._check, text) or not is_clarifying(text)):
                await self._grade_check(text)
                return
            if fw.kind in ("injection", "unsafe", "cheating", "safeguarding"):
                await self._refuse(fw)
                return
            if fw.kind == "confusion" or self.confusion.is_repeat(text):
                signal = "phrase" if fw.kind == "confusion" else "repeat"
                if self.confusion.add(signal, text) or fw.kind == "confusion":
                    await self._reexplain(text)
                    return
            self.stats["questions"] += 1
            await self.set_state(State.THINKING)
            await self.send_class({"type": "gesture", "name": "think"})
            self._task = asyncio.create_task(self._answer(text, fw, triage))

    async def _raise_alert(self, text: str):
        alert = self.alerts.add("Safeguarding concern raised by a student. Please check in now.", text)
        self.log("safeguarding", "alert", {"alert_id": alert["alert_id"]})      # the words stay out of the log
        await self.send_console(alert)

    async def _triage(self, text: str) -> str:
        kind = await self.triage.screen(text)
        if kind == "safeguarding":
            await self._raise_alert(text)
        elif kind == "unavailable":
            # The word patterns and the release gate still apply, but the teacher must know the screen is down.
            self.log("safeguarding", "screen.unavailable", {})
            await self.send_console({"type": "notice", "text": "AI safety screening did not answer. "
                                     "Only word patterns checked the last student message."})
            return "ok"
        return kind

    async def on_lost_button(self):
        async with self._lock:
            need = self.confusion.add("button")
            await self.send_console({"type": "signal", "signal": "lost", "score": round(self.confusion.score, 2)})
            if need and self.state in (State.TEACHING, State.LISTENING):
                await self._halt("As I was saying, ")
                await self.set_state(State.LISTENING)
                await self._reexplain("I'm lost")

    # ------------------------------------------------------------- responses
    async def _refuse(self, fw):
        self.stats["blocked"] += 1
        line = REFUSAL_LINES.get(fw.kind, REFUSAL_LINES["default"])
        self.log("policy", "release", {"tier": 3, "action": "refuse", "kind": fw.kind})
        await self.set_state(State.ANSWERING)
        await self.speak(line, "system", then=self._continue_lesson, gesture="calm")

    async def _reexplain(self, text: str):
        """Switch representation for the current (or just finished) segment."""
        self.stats["reexplained"] += 1
        self.confusion.reset()
        segs = self.lesson.segments
        started = self.cursor.sentence > 0 or bool(self._resume_prefix)   # interrupted inside this segment
        idx = self.cursor.segment if started else max(self.cursor.segment - 1, 0)
        seg = segs[min(idx, len(segs) - 1)]
        alt = self.lesson.alternatives.get(seg.id)
        if alt:
            await self.set_state(State.ANSWERING)
            self.log("policy", "release", {"tier": 0, "kind": "alternative", "segment": seg.id})
            await self.board(self.whiteboard.render(alt.get("board", [])))
            sentences = split_sentences("Let me show you another way. " + alt["say"])
            await self._speak_chain(sentences, "answer", self._resume_after_answer, gesture="explain")
        else:
            await self.set_state(State.THINKING)
            self._task = asyncio.create_task(self._answer(f"Explain this again more simply: {seg.say}", None))

    async def _speak_chain(self, sentences: List[str], source: str, final: Callable[[], Awaitable[None]],
                           gesture: str = "talk"):
        """Speak sentences one by one so an interruption cuts in at a sentence boundary."""
        if not sentences:
            await final()
            return

        async def next_one(rest=list(sentences[1:])):
            if self.state != State.ANSWERING:
                return
            await self._speak_chain(rest, source, final, gesture="talk")
        await self.speak(sentences[0], source, then=next_one, gesture=gesture)

    async def _resume_after_answer(self):
        await self.speak("Let's carry on.", "system", then=self._continue_lesson)

    async def _grade_check(self, text: str):
        check, self._check = self._check, None
        if grade_check(check, text):
            await self.set_state(State.ANSWERING)
            self.log("assessment", "check", {"correct": True})
            await self.speak(check.get("praise", "Yes, exactly right. Great work."), "lesson",
                             then=self._continue_lesson, gesture="nod")
        else:
            self.log("assessment", "check", {"correct": False, "reply": Private(text[:80])})
            if self.confusion.add("wrong", text):
                await self._reexplain(text)
            else:
                await self.set_state(State.ANSWERING)
                await self.speak(check.get("hint", "Not quite. Have another look at the board."), "lesson",
                                 then=self._continue_lesson, gesture="explain")

    async def _answer(self, question: str, fw, triage: Optional[asyncio.Task] = None):
        """Generate, render, verify, decide. Runs as a task so a barge-in can cancel it."""
        try:
            deadline = time.monotonic() + ANSWER_TIMEOUT_S
            cand, commands, verdict, kind, late = {"say": ""}, [], Verdict(), "ok", ""

            async def draft():
                nonlocal cand, commands, verdict
                cand = await self.dialogue.answer(question, self._current_context())
                commands = self.whiteboard.render(cand.get("board", []))
                verdict = await self.verifier.check(cand["say"], commands, question)

            try:
                await asyncio.wait_for(draft(), ANSWER_TIMEOUT_S)
            except asyncio.TimeoutError:
                late = "the answer or its checks took too long"
            if triage is not None:
                done, _ = await asyncio.wait({triage}, timeout=max(0.0, deadline - time.monotonic()))
                if done:
                    kind = triage.result()
                else:                           # it keeps running, so an alert can still reach the teacher
                    late = "the safety screen has not finished"
            if kind != "ok":                    # the model saw what the word patterns missed
                async with self._lock:
                    if self.state == State.THINKING:
                        await self._refuse(firewall.FirewallResult(kind, question))
                return
            decision = decide("generated", verdict, fw, self.policy)
            if late:
                decision = type(decision)(2, "hold", late)
            elif cand.get("needs_teacher") or not cand["say"]:
                decision = type(decision)(2, "hold", "agent asked for the teacher")
            self.log("verifier", "verdict", {"private": Private({"question": question[:200], "say": cand["say"][:300],
                                                                 **verdict.as_dict()}),
                                             "grounding": round(verdict.grounding, 3),
                                             "supported": verdict.supported, "math_ok": verdict.math_ok})
            self.log("policy", "release", {"tier": decision.tier, "action": decision.action,
                                           "reason": Private(decision.reason)})
            async with self._lock:
                if self.state != State.THINKING:
                    return   # interrupted while thinking
                if decision.action == "show":
                    await self.set_state(State.ANSWERING)
                    self.dialogue.remember(question, cand["say"])
                    await self.board(commands)
                    await self._speak_chain(split_sentences(cand["say"]), "answer", self._resume_after_answer,
                                            gesture="explain" if commands else "talk")
                else:
                    self.stats["held"] += 1
                    hold_id = uuid.uuid4().hex[:6]
                    self.holds[hold_id] = {"question": question, "say": cand["say"], "board": commands,
                                           "reason": decision.reason, "verdict": verdict.as_dict()}
                    await self.send_console({"type": "hold", "hold_id": hold_id, **self.holds[hold_id]})
                    await self.set_state(State.ANSWERING)
                    await self.speak("Good question. Let me check that with your teacher, and we'll come back to it.",
                                     "system", then=self._continue_lesson, gesture="nod")
        except asyncio.CancelledError:
            self.log("session", "answer_cancelled", {"question": Private(question[:120])})
            raise
        except Exception as exc:
            self.log("session", "answer_error", {"error": type(exc).__name__, "message": Private(str(exc)[:300])})
            async with self._lock:
                if self.state == State.THINKING:
                    await self.set_state(State.ANSWERING)
                    await self.speak(REFUSAL_LINES["default"], "system", then=self._continue_lesson)

    # ----------------------------------------------------------- teacher console
    async def teacher(self, command: str, hold_id: str = "", text: str = ""):
        async with self._lock:
            self.log("teacher", f"console.{command}", {"hold_id": hold_id})
            live = self.state not in (State.IDLE, State.ENDED)
            if command == "pause" and live and self.state != State.PAUSED:
                await self._halt("Right, where were we. ")
                await self.set_state(State.PAUSED)
            elif command == "resume" and self.state == State.PAUSED:
                await self._continue_lesson()
            elif command == "skip" and live:
                if self._delivering in self._pending_interjections:
                    self._pending_interjections.remove(self._delivering)       # skip what is being said
                if not self._check:             # an open check already sits between segments
                    self.cursor = Cursor(self.cursor.segment + 1, 0)
                self._check = None
                await self._halt("")
                self._resume_prefix = ""
                if self.state != State.PAUSED:          # while paused, only the place in the lesson moves
                    await self._continue_lesson()
            elif command == "stop" and self.state != State.ENDED:
                await self._halt("")
                await self.set_state(State.ENDED)
                await self._report()
            elif command in ("approve", "reject") and hold_id in self.holds:
                hold = self.holds.pop(hold_id)
                if command == "approve":
                    self.log("policy", "release", {"tier": 2, "action": "teacher_approved", "hold_id": hold_id})
                    self._pending_interjections.append(hold)
            elif command == "say" and text:
                # the teacher types a line for the AI teacher to say at the next boundary
                self._pending_interjections.append({"question": "", "say": text, "board": []})
