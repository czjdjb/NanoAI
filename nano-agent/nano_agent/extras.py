"""Optional text resources: explicit rules and named task templates, no execution."""
import hashlib
import json
from pathlib import Path
import re

MAX_RESOURCE_BYTES = 32000
MAX_MANIFEST_BYTES = 64000


class Extras:
    def __init__(self, workspace):
        self.root = Path(workspace).resolve()
        self.base = self.root / "extras"

    def _path(self, relative):
        if not isinstance(relative, str):
            raise ValueError("extra path must be a relative Markdown path")
        raw = Path(relative)
        if raw.is_absolute() or ":" in relative or "\\" in relative or ".." in raw.parts or raw.suffix != ".md":
            raise ValueError("extra path must be a relative Markdown path without traversal")
        base, path = self.base.resolve(), (self.base / raw).resolve()
        if not base.is_relative_to(self.root) or not path.is_relative_to(base):
            raise ValueError("extra path outside workspace extras directory")
        return path

    def list(self):
        manifest = self.base / "manifest.json"
        if not manifest.exists():
            return []
        if not self.base.resolve().is_relative_to(self.root) or not manifest.resolve().is_relative_to(self.base.resolve()):
            raise ValueError("extras manifest outside workspace extras directory")
        with manifest.open("rb") as stream:
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError("extras manifest exceeds 64000 bytes")
        document = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(document, dict) or document.get("version") != 1:
            raise ValueError("extras manifest requires version=1")
        resources = document.get("resources")
        if not isinstance(resources, list) or len(resources) > 128:
            raise ValueError("extras resources must be a list of at most 128 entries")
        entries, seen = [], set()
        for row in resources:
            if not isinstance(row, dict):
                raise ValueError("invalid extra entry")
            kind, name = row.get("kind"), row.get("name")
            if kind not in {"rule", "prompt"} or not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
                raise ValueError("extra requires kind=rule/prompt and a simple lowercase name")
            if (kind, name) in seen:
                raise ValueError("duplicate extra kind/name")
            description = row.get("description", "")
            if not isinstance(description, str) or len(description) > 512:
                raise ValueError("extra description must be at most 512 characters")
            self._path(row.get("path"))
            seen.add((kind, name))
            entries.append({"kind": kind, "name": name, "path": row["path"], "description": description})
        return sorted(entries, key=lambda e: (e["kind"], e["name"]))

    def load(self, kind, name):
        entry = next((e for e in self.list() if e["kind"] == kind and e["name"] == name), None)
        if entry is None:
            raise ValueError(f"unknown extra {kind}: {name}")
        with self._path(entry["path"]).open("rb") as stream:
            raw = stream.read(MAX_RESOURCE_BYTES + 1)
        if len(raw) > MAX_RESOURCE_BYTES:
            raise ValueError("extra resource exceeds 32000 bytes")
        text = raw.decode("utf-8-sig")
        if not text.strip():
            raise ValueError("extra resource is empty")
        return text, {**entry, "sha256": hashlib.sha256(raw).hexdigest()}

    def rules(self, names):
        parts, resources = [], []
        # No selections means no manifest I/O and no prefix change.
        for name in sorted(set(names)):
            text, resource = self.load("rule", name)
            parts.append(f"[rule:{name}]\n{text}")
            resources.append(resource)
        combined = "\n\n".join(parts)
        if len(combined.encode("utf-8")) > MAX_RESOURCE_BYTES:
            raise ValueError("combined extra rules exceed 32000 bytes")
        return combined, resources

    def render(self, name, task):
        text, resource = self.load("prompt", name)
        variables = set(re.findall(r"\{\{([^{}]*)\}\}", text))
        if variables != {"task"}:
            raise ValueError("prompt template must use {{task}} and no other variables")
        expanded = text.replace("{{task}}", task)
        if len(expanded.encode("utf-8")) > 64000:
            raise ValueError("expanded template exceeds 64000 bytes; split the task")
        return expanded, resource
