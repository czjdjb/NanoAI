"""Keep large observations on disk, with an explicit line-readable pointer."""
from pathlib import Path
from uuid import uuid4


class Spill:
    def __init__(self, root, session, threshold=4000, preview=400):
        self.root = Path(root)
        self.session = session
        self.threshold = threshold
        self.preview = preview

    def process(self, text):
        text = str(text)
        if len(text) <= self.threshold:
            return text
        relative = f".nano_agent/spill/{uuid4().hex}.txt"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
        self.session.emit("spill", path=relative, chars=len(text))
        return (f"[SPILL {len(text)} chars → {relative}]\n{text[:self.preview]}\n"
                f"...\n{text[-self.preview:]}\n"
                f"Use read_file(path='{relative}', start=1, end=40) to inspect lines.")


def bounded(text, limit):
    text = str(text)
    marker = "\n[TRUNCATED: hard input/output limit; request smaller chunks]"
    return text if len(text) <= limit else text[:max(0, limit - len(marker))] + marker
