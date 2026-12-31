"""Keeps the engine off the network.

Detection never downloads anything. Optional models are used only if they are
already on this computer. To fetch one, a person has to ask for it:

    python -m hush_engine.offline openai/privacy-filter
    python -m hush_engine.offline letopis
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence


class ModelNotDownloaded(RuntimeError):
    """An optional model is switched on but is not on this computer."""


_problems: Dict[str, str] = {}      # switch in the settings: why that model is not used


def report(switch: str, problem: Optional[str]) -> None:
    """Record why a model that is switched on cannot be used, or None once it works."""
    if problem is None:
        _problems.pop(switch, None)
    else:
        _problems[switch] = problem


def warnings() -> List[Dict[str, str]]:
    """Models that are switched on but were not used, so a scan did less than was asked for."""
    from .detection_config import get_config
    config = get_config()
    on = {**config.get_enabled_integrations(), "openai_privacy_filter": config.get_privacy_filter_mode() != "off"}
    return [{"model": switch, "message": problem} for switch, problem in _problems.items() if on.get(switch)]


def local_model(name: str, revision: Optional[str] = None, files: Optional[Sequence[str]] = None) -> str:
    """Folder of a Hugging Face model that is already on disk.

    files: the ones the engine needs, such as "*.json". Without it the whole
    repository must be there, or huggingface_hub calls the copy incomplete.

    Loading from the folder, not the name, means no library contacts the Hub.
    """
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    try:
        folder = snapshot_download(name, revision=revision, local_files_only=True, allow_patterns=files)
        missing = [f for f in files or [] if not any(Path(folder).glob(f))]     # older hub versions do not check
        if missing:
            raise FileNotFoundError(", ".join(missing))
        return folder
    except Exception as e:
        raise ModelNotDownloaded(
            f"{name} is not on this computer. To download it, run: python -m hush_engine.offline {name}"
        ) from e


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit("usage: python -m hush_engine.offline <model name>")
    from huggingface_hub import snapshot_download

    from .detectors import letopis
    from .detectors import privacy_filter_recognizer as privacy_filter
    name = letopis.MODEL_ID if argv[0] == "letopis" else argv[0]
    revision, files = {privacy_filter._DEFAULT_MODEL_ID: (privacy_filter._PINNED_REVISION, privacy_filter.needed_files()),
                       letopis.MODEL_ID: (letopis.REVISION, letopis.FILES)}.get(name, (None, None))
    print(snapshot_download(name, revision=revision, allow_patterns=files))


if __name__ == "__main__":
    main()
