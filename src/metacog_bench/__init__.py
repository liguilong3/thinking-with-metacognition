"""Tools for studying exploration, exploitation and metacognition."""

__version__ = "0.2.0"

from .chat import ChatModel
from .comparison import Report, compare
from .experiment import Evaluation, evaluate
from .runner import preview_prompt, run_task
from .tasks.two_arm.templates import load_templates

__all__ = [
    "ChatModel",
    "Evaluation",
    "Report",
    "compare",
    "evaluate",
    "load_templates",
    "preview_prompt",
    "run_task",
]
