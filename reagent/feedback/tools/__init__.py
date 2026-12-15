"""The agents' tools, all served by one in-process MCP server (reagent/feedback/agents.py).

    read_artifact            artifacts.py   the diagnosis agent's read path into its run (one tool
                                            per task catalogue)
    submit_diagnosis         diagnosis.py   the diagnosis agent's feedback and memory entry
    submit_style_diagnosis   style.py       the style agent's capture-style analysis
    submit_image_diagnosis   image.py       the image agent's scene and style feedback (IF)

Every handler acts on the run given to `bind(run)`, for `run.current_iter`.
"""
from .artifacts import read_artifact_tool
from .common import bind, current, fail, ok
from .diagnosis import submit_diagnosis
from .image import submit_image_diagnosis
from .style import submit_style_diagnosis


def tools_for(catalogue_name: str) -> list:
    """The server's tools for a task catalogue, in the paper's order (the order the agent's tool
    list is built in)."""
    return [submit_diagnosis, submit_style_diagnosis, submit_image_diagnosis,
            read_artifact_tool(catalogue_name)]


__all__ = ["bind", "current", "fail", "ok", "read_artifact_tool", "submit_diagnosis",
           "submit_image_diagnosis", "submit_style_diagnosis", "tools_for"]
