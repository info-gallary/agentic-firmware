"""Atlas Firmware -- agentic companion firmware for PX4 vehicles.

Boot sequence, in one line: detect what hardware is attached, bind the MCP
modules that can drive it, and let a language model (any provider) accomplish
a task using only the tools those modules expose -- with every actuating call
screened by a safety kernel the model cannot reach.

PX4 remains the flight firmware. This package runs beside it on a companion
computer and never touches flight-controller failsafes.
"""
__version__ = "0.1.0"
