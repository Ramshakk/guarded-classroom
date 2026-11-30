"""Scoped agent identities and the tool gateway.

Each agent gets the minimum permissions it needs. All tool calls go through
ToolGateway, which refuses anything outside an agent's scope and audits every
call. No agent has network access during class.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet


@dataclass(frozen=True)
class AgentIdentity:
    name: str
    tools: FrozenSet[str] = field(default_factory=frozenset)
    can_speak: bool = False
    can_draw: bool = False


PLANNER = AgentIdentity("lesson_planner", frozenset({"lesson.read"}))
DIALOGUE = AgentIdentity("dialogue", frozenset({"corpus.search", "llm.complete"}), can_speak=True)
WHITEBOARD = AgentIdentity(
    "whiteboard",
    frozenset({"board.title", "board.text", "board.equation", "board.steps", "board.plot", "board.projectile",
               "board.reaction", "board.clear", "board.highlight", "math.verify"}),
    can_draw=True,
)
ASSESSMENT = AgentIdentity("assessment", frozenset({"lesson.read", "corpus.search"}))
VERIFIER = AgentIdentity("verifier", frozenset({"corpus.search", "math.verify"}))


class ToolPermissionError(PermissionError):
    pass


class ToolGateway:
    def __init__(self, audit, session_id: str = ""):
        self._tools: Dict[str, Callable[..., Any]] = {}
        self.audit = audit
        self.session_id = session_id

    def register(self, name: str, fn: Callable[..., Any]):
        self._tools[name] = fn

    def call(self, identity: AgentIdentity, tool: str, **kwargs):
        if tool not in identity.tools:
            self.audit.write(identity.name, "tool.denied", {"tool": tool}, self.session_id)
            raise ToolPermissionError(f"{identity.name} may not call {tool}")
        if tool not in self._tools:
            raise KeyError(f"unknown tool {tool}")
        self.audit.write(identity.name, "tool.call", {"tool": tool}, self.session_id)
        return self._tools[tool](**kwargs)
