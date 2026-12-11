"""Replaceable, bounded formats for returning a read-only investigation."""
import json
from .protocol import bounded
from .session import canonical

HANDOFF_LIMIT = 1200


class SummaryHandoff:
    name = "summary"

    def prompt(self, task, limit):
        return task

    def render(self, result, child):
        return bounded(f"[{result['status']}] " + result["answer"], HANDOFF_LIMIT)


class EvidenceHandoff(SummaryHandoff):
    name = "evidence"
    instruction = (
        '\n\nReturn a compact JSON object with keys "finding", "refs", and "limits". '
        'Use short strings for finding and limits. Preserve exact values, negation and unknown conditions. '
        'Use 1–3 references such as [["settings.txt",2]], only to lines you actually read with read_file. '
        'If evidence is unavailable, give an honest plain-text summary.'
    )

    def prompt(self, task, limit):
        return task + self.instruction if len(task) + len(self.instruction) <= limit else task

    def render(self, result, child):
        answer = result["answer"]
        if result["status"] == "success" and len(answer) <= HANDOFF_LIMIT:
            try:
                packed = self._pack(json.loads(answer), child)
                if len(packed) <= HANDOFF_LIMIT:
                    return packed
            except (ValueError, OSError, RuntimeError):
                pass
        return bounded("[unverified handoff; verify sources] " + super().render(result, child), HANDOFF_LIMIT)

    def _pack(self, data, child):
        if (not isinstance(data, dict) or set(data) != {"finding", "refs", "limits"}
                or not isinstance(data["finding"], str) or not data["finding"].strip()
                or not isinstance(data["limits"], str)
                or not isinstance(data["refs"], list) or not 1 <= len(data["refs"]) <= 3):
            raise ValueError("invalid evidence handoff")
        reads, results = {}, []
        for event in child.session.events:
            kind, item = event["type"], event["data"]
            if kind == "tool_call" and item["tool"] == "read_file":
                reads[item["id"]] = item["arguments"]
            elif kind == "tool_result" and item["id"] in reads:
                arguments = reads.pop(item["id"])
                if item["status"] == "success":
                    source = child.tools.path(json.loads(arguments)["path"])
                    results.append((source, item["result"].split("\n")))
        refs = []
        for ref in data["refs"]:
            if (not isinstance(ref, list) or len(ref) != 2 or not isinstance(ref[0], str)
                    or type(ref[1]) is not int or ref[1] < 1):
                raise ValueError("invalid evidence reference")
            path, line = child.tools.path(ref[0]), ref[1]
            if not any(path == source and any(row.startswith(f"{line}: ") for row in rows)
                       for source, rows in results):
                raise ValueError("reference was not observed")
            refs.append([path.relative_to(child.root).as_posix(), line])
        return "[success] " + canonical({**data, "refs": refs})


HANDOFF_POLICIES = {policy.name: policy for policy in (SummaryHandoff, EvidenceHandoff)}
