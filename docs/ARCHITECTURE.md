# Architecture

Guarded Classroom is an animated AI co-teacher that a human teacher supervises. One rule shapes the design:
**the agent that writes an answer never decides whether students see it.** Separate checks decide, and anything they
cannot confirm goes to the teacher.

- [The whole system](#the-whole-system)
- [What happens to a student's question](#what-happens-to-a-students-question)
- [Release rules](#release-rules)
- [Class states](#class-states)
- [Components](#components)
- [Data, privacy and access](#data-privacy-and-access)
- [Time limits](#time-limits)
- [Design choices](#design-choices)
- [Known limits](#known-limits)

## The whole system

```mermaid
flowchart TB
  screen["<b>Classroom screen</b><br/>3D teacher, whiteboard, speech"]
  console["<b>Teacher console</b><br/>decisions, alerts, pause, stop"]
  subgraph server["Server on the school's computer"]
    access["<b>Sign-in and roles</b>"]
    session["<b>Class session</b><br/>teaches, listens, resumes"]
    agents["<b>Agents: propose only</b><br/>dialogue, whiteboard, assessment"]
    control["<b>Control plane: decides</b><br/>word patterns, safety screen,<br/>verifier, release policy"]
    material["<b>Approved material</b><br/>lessons and notes"]
    audit["<b>Signed audit log</b>"]
    llm["<b>Model client</b>"]
  end
  model["<b>Language model</b><br/>offline, local or cloud"]

  screen <-->|WebSocket| access
  console <-->|WebSocket| access
  access <--> session
  session -->|question| agents
  agents -->|draft| control
  control -->|release, hold or refuse| session
  material --> agents
  material --> control
  control --> audit
  agents --> llm
  control --> llm
  llm <--> model
```

A physical stop button can also end the class, using its own token. The session and server write to the audit log too.

Everything inside the server box runs on one computer. With a cloud model, the question, recent class dialogue and
lesson notes leave that computer. With `offline` or a local Ollama model, they do not.

## What happens to a student's question

```mermaid
sequenceDiagram
  autonumber
  participant St as Student
  participant C as Classroom screen
  participant S as Class session
  participant T as Safety screen
  participant D as Dialogue agent
  participant V as Verifier
  participant H as Human teacher

  St->>C: Starts speaking
  C->>C: Stops the teacher's voice at once
  C->>S: barge_in, then the words
  S->>S: Checks word patterns
  alt Patterns find a safeguarding concern
    S->>H: Urgent alert
    S->>C: Kind, fixed reply
  else Patterns find an attack, cheating or unsafe request
    S->>C: Fixed refusal
  else Student is confused
    S->>C: Approved alternative explanation
  else Question
    par Safety screen
      S->>T: Student's words
      T-->>H: Alert if concerning, even if late
    and Draft and check
      S->>D: Question and all lesson notes
      D-->>S: Draft words and board items
      S->>V: Draft, without treating the question as evidence
      V-->>S: Verdict for every sentence
    end
    alt Everything passed within 25 seconds
      S->>C: Speaks and draws the answer
    else Safety screen flagged it
      S->>C: Fixed refusal
    else Failed, late or not checkable
      S->>C: "Let me check with your teacher"
      S->>H: Question, draft and reason
      H-->>S: Approve or reject
    end
  end
  S->>C: Resumes the interrupted sentence
```

The safety screen runs on every message the word patterns did not already flag as a safeguarding concern, whatever
the class is doing. The diagram shows it only for questions, where the answer waits for it.

## Release rules

| Tier | What it covers | What happens |
|---|---|---|
| 0 | Lesson material the teacher approved | Shown |
| 1 | New text where every check passed | Shown and logged |
| 2 | Unsupported, off topic, unsuitable language, late or not checkable | Held for the teacher |
| 3 | Unsafe, safeguarding, attack or cheating requests | Refused; safeguarding also alerts the teacher |

New text passes only if all of these are true:

1. **Every sentence is supported.** It appears word for word in the approved material, or a second model call says a note
   supports it *and* quotes the words that prove it. Code then checks that the quote is really in the notes.
2. **The maths checks out.** SymPy verifies equations through a small, restricted parser.
3. **The language is suitable,** in speech and on the board.
4. **It is about this lesson.**

A failed, missing or late check counts as "not supported". It never counts as "fine".

## Class states

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> TEACHING: start
  TEACHING --> LISTENING: student speaks
  LISTENING --> THINKING: question
  LISTENING --> TEACHING: silence or re-explanation
  LISTENING --> ANSWERING: fixed reply
  THINKING --> ANSWERING: released or held
  THINKING --> LISTENING: interrupted
  ANSWERING --> TEACHING: resume lesson
  ANSWERING --> LISTENING: interrupted
  TEACHING --> PAUSED: teacher pauses
  PAUSED --> TEACHING: teacher resumes
  TEACHING --> ENDED: finished or stopped
  ENDED --> [*]
```

The main paths are shown. The teacher can also pause from LISTENING, THINKING and ANSWERING, and stop from any state.
`TRANSITIONS` in [`server/session.py`](../server/session.py) is the full list, and any other change raises an error.

## Components

| Part | What it does | Code |
|---|---|---|
| Classroom screen | 3D room, animated teacher, whiteboard, speech | [`web/index.html`](../web/index.html), [`web/js/`](../web/js) |
| Teacher console | Held answers, alerts, transcript, controls, audit view | [`web/console.html`](../web/console.html) |
| Server | Pages, API, WebSockets | [`server/main.py`](../server/main.py) |
| Sign-in | Teacher and classroom roles, stop-button token | [`server/auth.py`](../server/auth.py) |
| Class session | States, interruptions, resuming, holds | [`server/session.py`](../server/session.py) |
| Lesson | Reads the approved lesson one sentence at a time | [`server/agents/lesson.py`](../server/agents/lesson.py) |
| Dialogue agent | Drafts answers from this lesson's notes | [`server/agents/dialogue.py`](../server/agents/dialogue.py) |
| Whiteboard agent | Turns requests into a fixed set of board tools | [`server/agents/whiteboard.py`](../server/agents/whiteboard.py), [`board_tools.py`](../server/agents/board_tools.py) |
| Assessment | Notices confusion, marks quick checks | [`server/agents/assessment.py`](../server/agents/assessment.py) |
| Model client | One interface to every model provider | [`server/agents/llm.py`](../server/agents/llm.py) |
| Notes | Limits each lesson to its own notes, sets aside paragraphs that contain instructions | [`server/knowledge/corpus.py`](../server/knowledge/corpus.py) |
| Word patterns | Fast first look at student input | [`server/control/firewall.py`](../server/control/firewall.py) |
| Safety screen | Model check for disclosures and attacks, stored alerts | [`server/control/safeguarding.py`](../server/control/safeguarding.py) |
| Verifier | Runs every check on a draft | [`server/control/verifier.py`](../server/control/verifier.py) |
| Fact check | Asks for a proving quote, then checks it | [`server/control/entailment.py`](../server/control/entailment.py) |
| Safe maths | Restricted maths parser | [`server/control/safemath.py`](../server/control/safemath.py) |
| Release policy | Turns a verdict into a tier | [`server/control/policy.py`](../server/control/policy.py) |
| Agent permissions | The tools each agent may use | [`server/control/identities.py`](../server/control/identities.py) |
| Audit log | Signed, partly encrypted record | [`server/control/audit.py`](../server/control/audit.py) |
| Server speech (optional) | Recognition and voice on the school's computer | [`server/speech/server_speech.py`](../server/speech/server_speech.py) |
| 3D assets | Scripts that build the room and 16 teachers | [`blender/`](../blender) |
| Lessons and notes | The approved material | [`curriculum/`](../curriculum) |
| Evaluation | Measures the checks with a live model | [`eval/`](../eval) |

[`flowchart.mmd`](flowchart.mmd) shows the lesson flow step by step.

## Data, privacy and access

| Data | Where it goes | Protection |
|---|---|---|
| Student audio | Stays on the device or the school's server by default | Cloud speech is off unless `speech.allow_cloud_speech` is true |
| Student words | Sent to the model provider, if a cloud one is configured | Use a local model to avoid this |
| Audit log | On the server | Signed records; student words encrypted, and unreadable after 30 days by default |
| Safeguarding alerts | On the server and the console | Kept across restarts until a teacher acknowledges them. Not encrypted, so protect the `data/` folder |
| API keys | Environment variables | Never written to the log or the repository |

| Role | Classroom screen | Console and audit log | Stop |
|---|---|---|---|
| Teacher code | Yes | Yes | Yes |
| Classroom code | Yes | No | No |
| Stop-button token | No | No | Yes |

Use HTTPS on a shared network, otherwise codes and class content travel unprotected.

## Time limits

| Limit | Value | When it runs out |
|---|---|---|
| Silence after an interruption | 6 seconds | The lesson resumes |
| Fact check | 20 seconds | The claims count as unsupported |
| Whole answer, with checks | 25 seconds | Held for the teacher |
| Safety screen | 45 seconds | The console says it did not answer |

## Design choices

| Choice | Why | Cost |
|---|---|---|
| Hold when unsure | A wrong answer in class is worse than a delay | More work for the teacher |
| Writer and checker are separate calls | A writer should not approve its own work | Slower; both use the same model, so they can share mistakes |
| Safety alerts may arrive late | A late alert is better than none | An alert can appear after the class has moved on |
| Notes only, no web search | The teacher knows exactly what can be taught | Good questions outside the notes are held |
| Board items come from fixed tools | A model cannot draw arbitrary content | New kinds of diagram need code |

## Known limits

- The safety checks were measured on small test sets written by an AI assistant, not by teachers or safeguarding
  professionals. See the [results](../README.md#input-screening).
- The safety screen can miss disclosures. It does not replace a supervising adult or the school's safeguarding process.
- On NVIDIA's free tier, the fact check is often too slow, so many good answers are held.
- One server runs one class at a time.
- It has not been tested with real students, classroom microphones, or server speech mode on real hardware.
