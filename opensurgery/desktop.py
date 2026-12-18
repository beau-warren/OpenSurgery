# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Install the workbench's per-user Linux desktop launcher on request."""

import fcntl
import os
import subprocess
from pathlib import Path


def desktop_directory():
    try:
        result = subprocess.run(["xdg-user-dir", "DESKTOP"], check=True, capture_output=True, text=True)
    except FileNotFoundError:
        return Path.home() / "Desktop"
    except subprocess.CalledProcessError as exc:
        raise ValueError("Could not locate the desktop with xdg-user-dir DESKTOP.") from exc
    directory = Path(result.stdout.removesuffix("\n"))
    if not directory.is_absolute() or directory.resolve() == Path.home().resolve():
        raise ValueError("Enable an XDG desktop folder to install the shortcut.")
    return directory


def install_shortcut(project):
    project = project.resolve()
    icon = project / "assets" / "opensurgery.png"
    if not (project / "opensurgery.sh").is_file() or not icon.is_file():
        raise ValueError("Run opensurgery.sh from an OpenSurgery checkout to install its shortcut.")
    # Keep the command constant. Path selects the checkout even with spaces or shell metacharacters.
    workdir = (
        str(project).replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    )
    contents = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=OpenSurgery\n"
        "Comment=Open the model surgery workbench\n"
        "Exec=/bin/sh ./opensurgery.sh\n"
        f"Path={workdir}\n"
        f"Icon={workdir}/assets/opensurgery.png\n"
        "Terminal=true\n"
        "Categories=Development;\n"
    ).encode()
    directory = desktop_directory()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "OpenSurgery.desktop"
    # File managers watch this directory. Create only the final name, and serialize
    # installers so a second request never inspects a partly written launcher.
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        try:
            launcher = target.open("xb")
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or target.read_bytes() != contents:
                raise ValueError(f"A different shortcut already exists at {target}.") from None
            target.chmod(0o755)
        else:
            try:
                with launcher:
                    launcher.write(contents)
                    launcher.flush()
                    os.fchmod(launcher.fileno(), 0o755)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
    finally:
        os.close(directory_fd)
    return target
