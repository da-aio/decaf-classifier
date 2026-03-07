"""
Prompt template loader.

Reads plain-text prompt files from the /prompts directory (project root level).
Each file contains a single template with a {text} placeholder.
"""

from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def load_prompt(name: str) -> str:
    """Load a prompt template by file name (without extension).

    Args:
        name: stem of the .txt file, e.g. 'stage1_de_classification'.

    Returns:
        The template string (whitespace-stripped).

    Raises:
        FileNotFoundError: if the file does not exist in /prompts.
    """
    path = _PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()
