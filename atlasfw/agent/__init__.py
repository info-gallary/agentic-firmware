"""The firmware agent: an LLM loop over the bound modules' tools."""
from .loop import HARDWARE_INVENTORY, TASK_COMPLETE, UPDATE_PLAN, Agent, TaskResult
from .prompts import build_system_prompt

__all__ = ["Agent", "TaskResult", "TASK_COMPLETE", "UPDATE_PLAN", "HARDWARE_INVENTORY", "build_system_prompt"]
