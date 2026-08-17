"""Project-manager agent — ADK port of langgraph-agent/my_agent/agent.py.

The original graph hand-wired: agent -> (approval | action | project_dashboard) ->
meter -> END, with two statically `.bind_tools()`-ed model variants (with/without
search_lernmedien) selected per request. ADK's LlmAgent already runs the
model/tool-call loop; what's left to port is the two request-shaping steps
(media preprocessing, lernmedien tool gating) as a before_model_callback, and
the metering step as an after_agent_callback. Approval (update_task_progress /
delete_task) and the dashboard "subgraph" are handled inside their own tools
now — see tools/project_tasks.py and tools/dashboard.py.
"""

from google.adk.agents.llm_agent import LlmAgent
from google.genai import types

from common.media import preprocess_attachments
from common.metering import make_meter_callback
from .instructions import system_instruction
from .tools import tools

_LERNMEDIEN_TOOL = "search_lernmedien"


async def _before_model(callback_context, llm_request) -> None:
    await preprocess_attachments(callback_context, llm_request)

    if (callback_context.state or {}).get("lernmedien"):
        return None

    # Mirrors the original's `_model_no_lernmedien` variant: strip search_lernmedien
    # from the outgoing request unless the session's auth metadata grants it.
    llm_request.tools_dict.pop(_LERNMEDIEN_TOOL, None)
    for tool in llm_request.config.tools or []:
        if tool.function_declarations:
            tool.function_declarations = [
                fd for fd in tool.function_declarations if fd.name != _LERNMEDIEN_TOOL
            ]
    return None


root_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="my_agent",
    description="Proactive project-manager assistant for Swiss construction site management.",
    instruction=system_instruction,
    tools=tools,
    before_model_callback=_before_model,
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=20000,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    ),
    after_agent_callback=make_meter_callback("agent_run", "agentUsage.used"),
)
