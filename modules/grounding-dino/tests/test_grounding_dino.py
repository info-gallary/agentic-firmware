"""Prompt building and label mapping; no weights needed."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("gdino_server", Path(__file__).resolve().parents[1] / "server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_all_labels_go_in_one_prompt():
    assert server.prompt_for(["person", "smoke"]) == "person. smoke."


def test_grounded_phrase_maps_back_to_a_requested_label():
    wanted = ["person", "fire truck"]
    assert server.match_label("person.", wanted) == "person"
    assert server.match_label("red fire truck", wanted) == "fire truck"
    assert server.match_label("dog", wanted) == "dog"


def test_weights_are_not_loaded_at_import():
    assert server._model is None
