"""Explicit append-only workspace relocation. Old messages/prefix stay unchanged."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
from .session import canonical, read_events


def relocate_log(path, workspace, old_base, backup_dir):
    path, workspace = Path(path), Path(workspace).resolve()
    if not path.resolve().is_relative_to(workspace):
        raise ValueError("session file outside target workspace")
    original = path.read_bytes()
    events, damaged = read_events(path)
    if damaged is not None:
        return {"path": str(path), "status": "skipped_torn_tail"}
    if not events or events[0]["type"] != "session_start":
        return {"path": str(path), "status": "skipped_no_session_header"}
    meta = dict(events[0]["data"])
    for event in events:
        if event["type"] == "workspace_relocated":
            meta.update(root=event["data"]["root"], path_aliases=event["data"]["path_aliases"])
    old_root = meta["root"]
    # This command intentionally handles the Windows -> Linux migration only.
    if len(old_root) < 2 or old_root[1] != ":":
        return {"path": str(path), "status": "unchanged"}
    try:
        suffix = PureWindowsPath(old_root).relative_to(PureWindowsPath(old_base))
    except ValueError:
        return {"path": str(path), "status": "unchanged"}
    new_root = workspace.joinpath(*suffix.parts).resolve()
    if not new_root.is_relative_to(workspace) or not new_root.is_dir():
        return {"path": str(path), "status": "skipped_missing_workspace", "root": str(new_root)}
    backup = Path(backup_dir) / path.relative_to(workspace)
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists():
        raise ValueError("backup already exists; refusing overwrite")
    shutil.copy2(path, backup)
    if path.read_bytes() != original:
        raise ValueError("session changed during relocation; stop its writer first")
    event = {
        "v": 1, "seq": len(events) + 1, "type": "workspace_relocated",
        "at": datetime.now(timezone.utc).isoformat(),
        "data": {"from_root": old_root, "root": str(new_root),
                 "path_aliases": {old_root: str(new_root)}},
    }
    with path.open("ab") as stream:
        if original and not original.endswith(b"\n"):
            stream.write(b"\n")
        stream.write((canonical(event) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    assert path.read_bytes().startswith(original)
    return {"path": str(path), "status": "relocated", "from_root": old_root,
            "root": str(new_root), "backup": str(backup)}


if __name__ == '__main__':
    raise SystemExit('The one-time migration CLI is retired. relocate_log remains available; old CLI is in the pre-redesign backup.')
