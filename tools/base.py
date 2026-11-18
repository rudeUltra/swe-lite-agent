"""Tool: something the model can call. Tools touch the sandbox only through ctx.env.

Tool functions return text for the model. Expected failures come back as "ERROR: ..."
strings so the model can recover; only BudgetExceeded / EnvError propagate.
"""

from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from agent.ctx import Ctx


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: type[BaseModel]  # JSON schema sent to the model; validates its arguments
    fn: Callable[[Any, Ctx], Coroutine[Any, Any, str]]
    read_only: bool = False  # only read-only tools may run concurrently within one turn

    def schema(self) -> dict[str, Any]:
        """OpenAI-style function schema (LiteLLM converts it per provider)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _strip_titles(self.params.model_json_schema()),
            },
        }


def _strip_titles(schema: Any) -> Any:
    """Drop pydantic's auto-generated "title" strings (noise for the model).

    A *property* named "title" maps to a dict, so it is kept.
    """
    if isinstance(schema, dict):
        return {
            k: _strip_titles(v)
            for k, v in schema.items()
            if not (k == "title" and isinstance(v, str))
        }
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema
