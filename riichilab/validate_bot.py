# SPDX-License-Identifier: MIT
"""Edit and run: plays a bot on RiichiLab until Ctrl+C (``python riichilab/validate_bot.py``). Other options:
``python -m riichilab --help``. The token (``MODEL_S_TOKEN`` for model_s) comes from the repository's ``.env``."""
import os
from pathlib import Path

from riichilab.__main__ import main

os.chdir(Path(__file__).resolve().parents[1])   # where .env is

# main(["tsumogiri", "--mode", "validate"])
# main(["epsilon_prism", "--mode", "ranked", "--bot-arg", "device=cuda"])
main(["model_s", "--mode", "ranked"])
