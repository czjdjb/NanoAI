"""Persistent, owned subprocess adapter; nano-vllm stays in its own environment."""
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from .nanovllm_protocol import MAX_FRAME, strict_json
from .protocol import ContextBudgetError, ModelResponse

WORKER = Path(__file__).with_name("nanovllm_worker.py")


class NanoVLLMModel:
    def __init__(self, model, repo, python, max_output_tokens=512, max_model_len=4096,
                 gpu_memory_utilization=0.35, temperature=0.1, timeout=120):
        for name, value in (("max_output_tokens", max_output_tokens), ("max_model_len", max_model_len)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if max_model_len < 256 or max_output_tokens >= max_model_len:
            raise ValueError("max_model_len must exceed output reserve and be at least 256")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not math.isfinite(temperature) or temperature <= 1e-10:
            raise ValueError("nano-vllm requires positive temperature")
        if not 0 < gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must be between 0 and 1")
        self.model, self.repo = (Path(p).expanduser().resolve(strict=True) for p in (model, repo))
        # Preserve the venv executable path: resolving its symlink bypasses the venv.
        self.python = Path(python).expanduser().absolute()
        if not self.model.is_dir() or not (self.repo / "nanovllm").is_dir() or not self.python.is_file():
            raise ValueError("expected local model/repo directories and a Python executable")
        self.max_output_tokens, self.max_model_len = max_output_tokens, max_model_len
        self.gpu_memory_utilization, self.temperature, self.timeout = gpu_memory_utilization, temperature, timeout
        self.process = None
        self.closed = False
        self._lock = threading.RLock()
        self._responses = queue.Queue(maxsize=2)
        self._stderr = None
        self._reader = None

    def fork(self):
        return self  # Stateless messages, serialized access, one shared GPU engine.

    def _read(self):
        try:
            while True:
                raw = self.process.stdout.readline(MAX_FRAME + 1)
                if not raw:
                    raise RuntimeError("nano-vllm worker exited; inspect engine diagnostics")
                if len(raw) > MAX_FRAME or not raw.endswith(b"\n"):
                    raise ValueError("invalid worker frame size")
                value = strict_json(raw)
                if not isinstance(value, dict):
                    raise ValueError("worker response must be an object")
                self._responses.put(value)
        except Exception as exc:
            self._responses.put(exc)

    def _receive(self):
        try:
            result = self._responses.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError(f"nano-vllm worker exceeded {self.timeout}s") from None
        if isinstance(result, Exception):
            raise result
        return result

    def _start(self):
        if self.closed:
            raise RuntimeError("nano-vllm adapter is closed; create a new instance")
        if self.process is not None:
            return
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        command = [str(self.python), "-u", "-B", str(WORKER), "--repo", str(self.repo),
                   "--model", str(self.model), "--max-model-len", str(self.max_model_len),
                   "--gpu-memory-utilization", str(self.gpu_memory_utilization),
                   "--temperature", str(self.temperature)]
        self._stderr = tempfile.TemporaryFile()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._stderr, cwd=WORKER.parent.parent, env=env, start_new_session=os.name == "posix")
        self._reader = threading.Thread(target=self._read, name="nano-vllm-protocol", daemon=True)
        self._reader.start()
        ready = self._receive()
        if ready.get("type") != "ready" or ready.get("v") != 1:
            raise RuntimeError("nano-vllm startup failed: " + str(ready)[:2000])

    def _diagnostics(self):
        if self._stderr is None:
            return ""
        self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, self._stderr.tell() - 3000))
        return self._stderr.read().decode("utf-8", errors="replace")

    def complete(self, messages, tools):
        with self._lock:
            try:
                self._start()
                request_id = uuid4().hex
                frame = (json.dumps({"id": request_id, "messages": messages, "tools": tools,
                    "max_output_tokens": self.max_output_tokens}, ensure_ascii=False, allow_nan=False) + "\n").encode()
                if len(frame) > MAX_FRAME:
                    raise ValueError("request exceeds worker protocol limit")
                started = time.perf_counter()
                self.process.stdin.write(frame)
                self.process.stdin.flush()
                response = self._receive()
                if response.get("id") != request_id:
                    raise RuntimeError("mismatched worker response ID")
                if response.get("error") == "context_limit":
                    raise ContextBudgetError(response["detail"])
                if response.get("error"):
                    raise RuntimeError(response.get("detail", str(response)))
                metrics = {**response["metrics"], "transport_ms": (time.perf_counter() - started) * 1000}
                return ModelResponse(response["message"], metrics, response["finish_reason"])
            except ContextBudgetError:
                raise
            except BaseException as exc:
                self.close(graceful=False)
                if isinstance(exc, Exception):
                    raise RuntimeError(f"{exc}\n{self._diagnostic_tail}".strip()) from exc
                raise

    def close(self, graceful=True):
        with self._lock:
            if self.closed:
                return
            self.closed = True
            process = self.process
            if process is not None:
                if process.poll() is None and graceful:
                    try:
                        process.stdin.write(b'{"type":"close"}\n')
                        process.stdin.flush()
                        process.wait(timeout=5)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if process.poll() is None:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                        process.wait(timeout=3)
                if self._reader:
                    self._reader.join(timeout=1)
                process.stdin.close()
                process.stdout.close()
            self._diagnostic_tail = self._diagnostics()
            if self._stderr is not None:
                self._stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
