"""Whiteboard agent: turns tool requests into exact drawing commands.

It runs under the WHITEBOARD identity, so it can call board.* and math.verify
only. Unknown or failing requests are dropped and audited, never drawn.
"""
from typing import Any, Dict, List

from ..control.audit import Private
from ..control.identities import WHITEBOARD, ToolPermissionError


class WhiteboardAgent:
    identity = WHITEBOARD

    def __init__(self, gateway, audit, session_id: str = ""):
        self.gateway = gateway
        self.audit = audit
        self.session_id = session_id

    def render(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        commands = []
        for req in requests[:6]:
            tool = req.get("tool", "")
            args = req.get("args", {}) or {}
            try:
                commands.append(self.gateway.call(self.identity, tool, **args))
            except ToolPermissionError:
                continue
            except Exception as exc:  # bad arguments: drop, don't draw something wrong
                self.audit.write(self.identity.name, "tool.error", {"tool": tool, "error": type(exc).__name__,
                                                                          "message": Private(str(exc)[:200])},
                                 self.session_id)
        return commands
