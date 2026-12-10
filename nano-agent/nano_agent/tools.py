"""Filesystem RAG and a deliberately narrow command runner; no shell eval."""
import os
import re
import shlex
import subprocess
import sys
import tempfile
import json
import time
from pathlib import Path
from .protocol import ToolResult
from .spill import bounded

S = {"type": "string"}
I = {"type": "integer"}
SPECS = {
    "read_file": ("Read inclusive lines; offset/max_chars can page a giant line",
        {"path": S, "start": I, "end": I, "offset": I, "max_chars": I}, ["path"]),
    "write_file": ("Write a workspace UTF-8 file", {"path": S, "content": S}, ["path", "content"]),
    "edit_file": ("Replace exactly one literal occurrence",
        {"path": S, "old": S, "new": S}, ["path", "old", "new"]),
    "glob": ("Find workspace paths; max 256 results", {"pattern": S}, ["pattern"]),
    "grep": ("Search UTF-8 lines with regex; max 256 matches",
        {"pattern": S, "path": S}, ["pattern"]),
    "run_shell": ("Safe commands only: pwd, echo, python --version, git status --short, git diff",
        {"command": S}, ["command"]),
}
READONLY = {"read_file", "glob", "grep"}


class Tools:
    def __init__(self, root, readonly=False, protected=(), path_aliases=None):
        self.root = Path(root).resolve()
        self.readonly = readonly
        self.protected = {Path(p).resolve() for p in protected}
        self.path_aliases = dict(path_aliases or {})

    def path(self, value, write=False):
        # Only explicit, journaled workspace aliases are accepted. The normal
        # resolve/boundary/protected-file checks below still apply afterwards.
        normalized = str(value).replace("\\", "/")
        for old_root, new_root in self.path_aliases.items():
            old = old_root.replace("\\", "/").rstrip("/")
            windows = len(old) > 1 and old[1] == ":"
            candidate = normalized.casefold() if windows else normalized
            prefix = old.casefold() if windows else old
            if candidate == prefix or candidate.startswith(prefix + "/"):
                value = str(Path(new_root) / normalized[len(old):].lstrip("/"))
                break
        raw = Path(value)
        for part in raw.parts:
            if part == raw.anchor or part in {".", ".."}:
                continue
            if ":" in part or part.rstrip(" .") != part:
                raise ValueError("ambiguous Windows path/alternate data stream denied")
        path = (self.root / value).resolve()
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            raise ValueError("path outside workspace") from None
        parts = tuple(x.lower() for x in relative.parts)
        if parts and parts[0] == ".nano_agent":
            if write or len(parts) < 2 or parts[1] != "spill":
                raise ValueError("agent internal state is protected")
        if write and (path in self.protected or parts[:1] == ("hooks",) or parts == ("hooks.json",)):
            raise ValueError("hook configuration and validator files are protected")
        return path

    def validate(self, name, args):
        if self.readonly and name not in READONLY:
            raise ValueError("read-only subagent")
        if "path" in args:
            self.path(args["path"], write=name in {"write_file", "edit_file"})
        if name == "run_shell":
            command = args.get("command", "")
            if re.search(r'[;&|<>`$\r\n]', command):
                raise ValueError("shell operators are forbidden")
            argv = shlex.split(command)
            allowed = argv[:1] == ["echo"] or argv in (["pwd"], ["python", "--version"],
                       ["git", "status", "--short"], ["git", "diff"])
            if not allowed:
                raise ValueError("command denied by strict allowlist")
        if name == "glob":
            self.path(args.get("pattern", "*").replace("*", "x").replace("?", "x"))

    def register(self, kernel):
        for name, (description, properties, required) in SPECS.items():
            if not self.readonly or name in READONLY:
                kernel.register(name, description, properties,
                                lambda name=name, **args: self.execute(name, args), required=required)

    def execute(self, name, args):
        self.validate(name, args)
        if name not in SPECS:
            raise ValueError(f"unknown tool {name}")
        result = getattr(self, name)(**args)
        return result if isinstance(result, ToolResult) else ToolResult(result)

    def call(self, name, args):
        """Legacy string interface shares the same dispatch and validation."""
        return self.execute(name, args).output

    def run_shell(self, command):
        argv = shlex.split(command)
        if argv[0] == "echo":
            return ToolResult(" ".join(argv[1:]), exit_code=0)
        if argv == ["pwd"]:
            return ToolResult(str(self.root), exit_code=0)
        if argv[0] == "python":
            argv[0] = sys.executable
        else:
            extra = ["--no-ext-diff", "--no-textconv", "--ignore-submodules"] if argv[1] == "diff" else []
            argv = ["git", "--no-pager", "-c", "core.fsmonitor=false", *argv[1:], *extra]
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_OPTIONAL_LOCKS"] = "0"
        env["GIT_CEILING_DIRECTORIES"] = str(self.root.parent)
        temporary = self.root / ".nano_agent/tmp"
        temporary.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=temporary) as stream:
            result = subprocess.run(argv, cwd=self.root, env=env, stdout=stream,
                                    stderr=stream, timeout=15)
            stream.seek(0)
            raw = stream.read(1_000_001)
        text = raw[:1_000_000].decode("utf-8", errors="replace")
        if len(raw) > 1_000_000:
            text += "\n[TRUNCATED: command output limit]"
        return ToolResult(f"exit_code={result.returncode}\n{text}",
                          "success" if result.returncode == 0 else "error", result.returncode)

    def read_file(self, path, start=1, end=200, offset=0, max_chars=65536):
        """Bound memory even for a single enormous line; offsets count characters.

        Normal reads retain source line numbers. A truncated line includes the
        next offset so the model can recover its middle instead of rereading
        the same preview forever. Offset paging requires one selected line.
        """
        if start < 1 or end < start or end - start > 2000:
            raise ValueError("invalid line range; use at most 2001 lines")
        if offset < 0 or not 1 <= max_chars <= 65536:
            raise ValueError("offset must be nonnegative; max_chars must be 1..65536")
        if offset and end != start:
            raise ValueError("offset paging requires start == end")
        result, used = [], 0
        with self.path(path).open(encoding="utf-8", errors="replace") as stream:
            for number in range(1, end + 1):
                remaining = offset if number == start else 0
                while remaining:
                    chunk = stream.readline(min(remaining, 65536))
                    remaining -= len(chunk)
                    if not chunk or chunk.endswith("\n"):
                        raise ValueError("offset exceeds selected line")
                line = stream.readline(max_chars + 1)
                if not line:
                    break
                truncated = len(line) > max_chars
                more_on_line = truncated and not line.endswith("\n")
                if more_on_line:
                    # Discard only for moving to the next line; the source stays intact.
                    while True:
                        chunk = stream.readline(65536)
                        if not chunk or chunk.endswith("\n"):
                            break
                if number >= start:
                    value = f"{number}: {line[:max_chars]}"
                    if truncated:
                        next_offset = (offset if number == start else 0) + max_chars
                        value += (
                            f"\n[TRUNCATED line {number}; read_file(path={path!r}, "
                            f"start={number}, end={number}, offset={next_offset}, "
                            f"max_chars={max_chars})]\n"
                        )
                    if used + len(value) > 1_000_000:
                        result.append("[TRUNCATED: read smaller line ranges]")
                        break
                    result.append(value)
                    used += len(value)
        return "".join(result)

    def write_file(self, path, content):
        path = self.path(path, write=True)
        if len(content) > 1_000_000:
            raise ValueError("write exceeds hard limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
        return f"wrote {path.relative_to(self.root).as_posix()} ({len(content)} chars)"

    def edit_file(self, path, old, new):
        path = self.path(path, write=True)
        if path.stat().st_size > 1_000_000:
            raise ValueError("file too large for edit_file")
        text = path.read_text(encoding="utf-8")
        if not old or text.count(old) != 1:
            raise ValueError("old text must match exactly once")
        return self.write_file(str(path), text.replace(old, new, 1))

    def glob(self, pattern):
        matches = []
        pattern = self.path(pattern).relative_to(self.root).as_posix()
        for path in self.root.glob(pattern):
            try:
                matches.append(self.path(str(path)).relative_to(self.root).as_posix())
            except ValueError:
                continue
            if len(matches) == 256:
                break
        return "\n".join(sorted(matches))

    def grep(self, pattern, path="."):
        regex, base, found = re.compile(pattern), self.path(path), []
        for candidate in ([base] if base.is_file() else base.rglob("*")):
            if not candidate.is_file() or candidate.stat().st_size > 1_000_000:
                continue
            try:
                candidate = self.path(str(candidate))
                with candidate.open(encoding="utf-8", errors="replace") as stream:
                    for number, line in enumerate(stream, 1):
                        if regex.search(line):
                            found.append(f"{candidate.relative_to(self.root).as_posix()}:{number}:{line[:500].rstrip()}")
                        if len(found) == 256:
                            return "\n".join(found)
            except (ValueError, OSError):
                continue
        return "\n".join(found)


class ToolExecutor:
    """One guarded pipeline, shared by every model and context policy."""
    def __init__(self, kernel, hooks, spill, session, input_limit, checkpoint=None):
        self.kernel, self.hooks, self.spill = kernel, hooks, spill
        self.session, self.input_limit = session, input_limit
        self.checkpoint = checkpoint or (lambda: None)

    def __call__(self, call, step_id):
        started = time.perf_counter()
        name, raw = call["function"]["name"], call["function"]["arguments"]
        self.session.emit("tool_call", id=call["id"], tool=name, step_id=step_id,
                          arguments=bounded(raw, self.input_limit))
        try:
            if len(raw) > self.input_limit:
                raise ValueError("tool arguments exceed hard limit; split the operation")
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be an object")
            decision = self.hooks.pre(name, args)
            self.session.emit("hook_pre", tool=name, decision=decision["decision"],
                              reason=decision.get("reason", ""), step_id=step_id)
            if decision["decision"] != "allow":
                self.session.emit("hook_deny", tool=name, reason=decision["reason"], step_id=step_id)
                outcome = ToolResult("ERROR PreToolUse: " + decision["reason"], "denied")
            else:
                self.checkpoint()
                value = self.kernel.execute(name, args)
                outcome = value if isinstance(value, ToolResult) else ToolResult(str(value))
                output, post = self.hooks.post_result(name, args, outcome.output)
                outcome.output = output
                if post["decision"] != "allow":
                    outcome.status = "error"
                self.session.emit("hook_post", tool=name, chars=len(output),
                                  decision=post["decision"], step_id=step_id)
        except Exception as exc:
            outcome = ToolResult(f"ERROR {type(exc).__name__}: {exc}", "error")
        output = self.spill.process(outcome.output) if self.spill else bounded(
            outcome.output, self.input_limit
        )
        # One durable result is also the model-facing message. No second-write gap.
        self.session.emit("tool_result", id=call["id"], tool=name, result=output,
                          status=outcome.status, exit_code=outcome.exit_code,
                          duration_ms=(time.perf_counter() - started) * 1000,
                          step_id=step_id, projects_message=True)

