"""Keeps the engine off the network.

Detection never downloads anything. Optional models are used only if they are
already on this computer. To fetch one, a person has to ask for it:

    python -m hush_engine.offline openai/privacy-filter
    python -m hush_engine.offline letopis
"""

import os
import sys
from typing import Optional


class ModelNotDownloaded(RuntimeError):
    """An optional model is switched on but is not on this computer."""


def local_model(name: str, revision: Optional[str] = None) -> str:
    """Folder of a Hugging Face model that is already on disk.

    Loading from the folder, not the name, means no library contacts the Hub.
    """
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(name, revision=revision, local_files_only=True)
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
    from .detectors.privacy_filter_recognizer import _DEFAULT_MODEL_ID, _PINNED_REVISION
    name = letopis.MODEL_ID if argv[0] == "letopis" else argv[0]
    revision = {_DEFAULT_MODEL_ID: _PINNED_REVISION, letopis.MODEL_ID: letopis.REVISION}.get(name)
    print(snapshot_download(name, revision=revision))


if __name__ == "__main__":
    main()
