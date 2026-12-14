"""Unpack the checksum-verified official AppWorld task bundle."""

from __future__ import annotations

import os
from pathlib import Path

from rsi_efficiency.catalog import APP_ROOT
from rsi_efficiency.common import ROOT


def main() -> None:
    os.environ["APPWORLD_ROOT"] = str(APP_ROOT)
    os.environ["APPWORLD_CACHE"] = str(ROOT / ".cache/appworld")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    import appworld
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.utils import unpack_bundle

    # Official wheel ships the implementation of the simulated apps as a code bundle.
    package = Path(appworld.__file__).parent
    unpack_bundle(
        bundle_file_path=str(package / ".source/apps.bundle"),
        base_directory=str(package),
        password=PASSWORD,
        salt=SALT,
    )
    unpack_bundle(
        bundle_file_path=str(ROOT / "data/raw/APP/data-0.1.0.bundle"),
        base_directory=str(APP_ROOT),
        password=PASSWORD,
        salt=SALT,
    )


if __name__ == "__main__":
    main()
