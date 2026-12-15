"""The agents of the diagnosis stage: their standing system prompts and their tools.

    diagnosis_agent   V_D. Reads this iteration's measurements, may read the run's own artifacts
                      (read_artifact), and submits the next iteration's feedback (submit_diagnosis).
                      Runs on Claude, Qwen or Codex (diagnosis.backend).
    style_agent       Reads the task's metric by capture-style cell and names the cells the next
                      iteration's style writer should target (submit_style_diagnosis). Runs on
                      Claude or Qwen (styles.backend); its prompt is the same for every task.
    image_agent       ImageFeedback (submit_image_diagnosis). Classification runs it on Claude, which
                      opens the confusion collages with Claude Code's built-in Read; detection and
                      segmentation run it on Qwen (reagent/feedback/diagnose.py builds those prompts).

The standing prompts are in reagent/assets/diagnosis/ (<task>/ for the task's own). All tools live
behind one in-process MCP server named `reagent`, built per read_artifact catalogue. Claude Code
shows an agent every tool of the servers it is given (an allow-list only grants permission), so a
Claude agent sees the server's four tools, as the paper's agents saw their harness's server.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .tools import read_artifact_tool, submit_diagnosis, submit_image_diagnosis, submit_style_diagnosis
from .tools import tools_for

SERVER_NAME = "reagent"
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "diagnosis"


@lru_cache(maxsize=None)
def server(catalogue_name: str = "scenes"):
    """The in-process MCP server holding every tool, with a task catalogue's read_artifact (one per
    catalogue per process)."""
    from claude_agent_sdk import create_sdk_mcp_server
    return create_sdk_mcp_server(name=SERVER_NAME, version="0.1.0", tools=tools_for(catalogue_name))


def tool_names(tools) -> list[str]:
    """An MCP tool's name as the agent sees it: mcp__<server>__<tool>."""
    return [f"mcp__{SERVER_NAME}__{t.name}" for t in tools]


def _uncomment(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()


def load_diagnosis_prompt(realization: bool = True, task: str = "detection",
                          final_newline: bool = True) -> str:
    """The diagnosis agent's standing system prompt for a task (assets/diagnosis/<task>/). Without
    `realization` the paragraph asking it to read scenes.yaml and tell omission from
    non-realization is left out (detection, segmentation). `final_newline`: the paper's detection
    and segmentation harnesses sent the prompt with one, the classification harness without
    (the task text's DIAGNOSIS_PROMPT_NEWLINE)."""
    text = (PROMPTS_DIR / task / "diagnosis_agent.md").read_text()
    if realization:
        text = text.replace("[[REALIZATION_CHECK]]", "").replace("[[/REALIZATION_CHECK]]", "")
    else:
        text = re.sub(r"\[\[REALIZATION_CHECK\]\].*?\[\[/REALIZATION_CHECK\]\]", "", text, flags=re.S)
    return _uncomment(text) + ("\n" if final_newline else "")


def load_image_prompt(task: str) -> str:
    """The image agent's standing system prompt on Claude (assets/diagnosis/<task>/image_agent.md;
    classification only)."""
    path = PROMPTS_DIR / task / "image_agent.md"
    if not path.exists():
        raise FileNotFoundError(f"[agents] {task} has no Claude image agent (no {path}); "
                                f"set image_feedback.backend: qwen")
    return _uncomment(path.read_text())


STYLE_AGENT_PROMPT = (PROMPTS_DIR / "style_agent.md").read_text().rstrip("\n")


@dataclass(frozen=True)
class Agent:
    prompt: str           # the default standing prompt (the stage passes the task's own)
    tools: tuple          # the MCP tool names it may call
    builtin: tuple = ()   # Claude Code built-in tools it gets


AGENTS = {
    "diagnosis_agent": Agent(prompt=load_diagnosis_prompt(),
                             tools=tuple(tool_names([submit_diagnosis, read_artifact_tool("scenes")]))),
    # no read_artifact: everything it needs is in its task
    "style_agent": Agent(prompt=STYLE_AGENT_PROMPT,
                         tools=tuple(tool_names([submit_style_diagnosis]))),
    # Read is how Claude Code shows it pixels; its prompt asks it to open only the paths it is given
    "image_agent": Agent(prompt=load_image_prompt("classification"),
                         tools=tuple(tool_names([submit_image_diagnosis])), builtin=("Read",)),
}


def tool_objects(agent_name: str, catalogue_name: str = "scenes") -> list:
    """The tools `agent_name` may call, as tool objects (what the Codex backend serves)."""
    names = set(AGENTS[agent_name].tools)
    return [t for t in tools_for(catalogue_name) if f"mcp__{SERVER_NAME}__{t.name}" in names]
