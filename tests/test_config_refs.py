"""Every C.<name> / config.<name> used anywhere in the code must exist in merge_rl/config.py.

Catches a deleted setting even though the simulator is not installed here."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from merge_rl import config  # noqa: E402


def test_all_config_references_exist():
    files = list((ROOT / "merge_rl").glob("*.py")) + list((ROOT / "scripts").glob("*.py")) + [ROOT / "app.py"]
    missing = []
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id in ("C", "config") and not hasattr(config, node.attr)):
                missing.append(f"{f.name}: {node.value.id}.{node.attr}")
    assert not missing, missing


def test_env_settings():
    assert config.OBSERVATION["vehicles_count"] == 5 and len(config.OBSERVATION["features"]) == 5
    assert config.MAX_EPISODE_STEPS == 200
