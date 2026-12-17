"""Opt-in OpenAI chat request preparation for Sabi-Noema 1.5."""
import json
from copy import deepcopy


def prepare_chat(messages, *, reasoning_effort=None, grounding="", combine_system=False):
    """Return request fields without changing input messages or image parts.

    Only set combine_system for trusted, conversation-wide instructions.
    Moving a later instruction to the front changes its scope.
    """
    systems = []
    turns = []
    for i, msg in enumerate(deepcopy(messages)):
        if msg["role"] == "system":
            if i and not combine_system:
                raise ValueError("Use combine_system=True only for global system instructions")
            if not isinstance(msg["content"], str):
                raise ValueError("System instructions must be text")
            systems.append(msg["content"])
            continue
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls") or []:
                fn = call["function"]
                args = fn.get("arguments")
                if args is None or args == "":
                    args = {}
                elif isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("Function arguments must encode a JSON object")
                # The OpenAI API accepts a JSON string. vLLM parses it for Jinja.
                fn["arguments"] = json.dumps(args, ensure_ascii=False)
        turns.append(msg)
    if grounding:
        systems.append(grounding)
    if systems:
        turns.insert(0, {"role": "system", "content": "\n\n".join(systems)})
    request = {"messages": turns}
    if reasoning_effort is not None:
        effort = "xhigh" if reasoning_effort == "high" else reasoning_effort
        if effort not in ("low", "medium", "xhigh"):
            raise ValueError("Supported reasoning efforts: low, medium, high, xhigh")
        request["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
    return request
