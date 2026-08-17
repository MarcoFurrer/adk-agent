"""Human-in-the-loop tool approval — ADK equivalent of the LangGraph
`interrupt()` + `approval_node` pattern used for `update_task_progress` /
`delete_task`.

Uses ADK 2.6.2's experimental ToolContext.request_confirmation / tool_confirmation
(see google.adk.tools.tool_confirmation.ToolConfirmation). Apply as the outermost
decorator so confirmation is requested *before* any access check or side effect —
same ordering as the original graph (interrupt happened before ToolNode ran).
"""

import asyncio
import inspect
import json
from functools import wraps
from typing import Callable

from google.adk.tools.tool_context import ToolContext


def require_confirmation(hint: str | Callable[..., str]):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, tool_context: ToolContext, **kwargs):
            if not tool_context.tool_confirmation:
                resolved_hint = hint(*args, **kwargs) if callable(hint) else hint
                tool_context.request_confirmation(hint=resolved_hint)
                return json.dumps({"error": "confirmation_required", "hint": resolved_hint})

            if not tool_context.tool_confirmation.confirmed:
                return json.dumps({"error": "Vom Nutzer abgelehnt."})

            if inspect.iscoroutinefunction(func):
                return await func(*args, tool_context=tool_context, **kwargs)
            return await asyncio.to_thread(func, *args, tool_context=tool_context, **kwargs)

        return wrapper

    return decorator
