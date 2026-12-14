"""Find four-symbol counterexamples to moving a merge before its old position.

Use the grammar alone to propose strings. Confirm each one against the pinned HF
implementation and the candidate. The old rule is a negative control, in Python,
isolated from the encoder that produces the actual training examples.
"""

import hashlib
import json
import struct

import pyarrow as pa


def rules(blob):
    magic, kind, _, _, singles, runs, count, _ = struct.unpack_from("<8I", blob)
    if magic != 0x31475042:
        raise ValueError("Invalid grammar")
    byte_ids = struct.unpack_from("<256I", blob, 32)
    start = 4 * (8 + 256 + 2 * singles + 2 * runs)
    merges = list(struct.iter_unpack("<3I", blob[start : start + count * 12]))
    return kind, byte_ids, merges


class Challenge:
    """Use a priority inversion and its overlapping competitor as a test generator."""

    def __init__(self, byte_ids, merges):
        self.byte_ids = byte_ids
        self.merges = merges
        self.born = {c: i for i, (_, _, c) in enumerate(merges)}
        self.rank = {(a, b): i for i, (a, b, _) in enumerate(merges)}
        self.infinity = len(merges)
        self.text = {symbol: bytes([i]) for i, symbol in enumerate(byte_ids)}
        self.left = {}
        self.right = {}
        self.incident = {}
        self.seeds = []
        for i, (a, b, _) in enumerate(merges):
            x, y = self.spelling(a), self.spelling(b)
            self.incident.setdefault(a, i)
            self.incident.setdefault(b, i)
            seam = x[-1:] + y[:1]
            if len(y) == 1:
                self.left.setdefault(seam, i)
            if len(x) == 1:
                self.right.setdefault(seam, i)
            if self.born.get(a, -1) > i or self.born.get(b, -1) > i:
                self.seeds.append(i)

    def spelling(self, symbol):
        if symbol not in self.text:
            a, b, _ = self.merges[self.born[symbol]]
            self.text[symbol] = self.spelling(a) + self.spelling(b)
        return self.text[symbol]

    def proposals(self):
        """A join of a bigram and a singleton outranks the bigram's birth.
        Append or prepend a byte forming a competing bigram with intermediate rank.
        """
        found = set()
        for i in self.seeds:
            a, b, _ = self.merges[i]
            x, y = self.spelling(a), self.spelling(b)
            if not (x + y).isascii() or len(x + y) != 3:
                continue
            for n, other in enumerate(self.byte_ids[:128]):
                if len(x) == 2 and i < self.rank.get((b, other), self.infinity) < self.born[a]:
                    found.add(x + y + bytes([n]))
                if len(y) == 2 and i < self.rank.get((other, a), self.infinity) < self.born[b]:
                    found.add(bytes([n]) + x + y)
        return sorted(found)

    def reduce(self, text, shortcut, guarded):
        """Replay the earlier hypothesis on one independent ASCII piece."""
        out = []
        trace = []
        at = 0
        while at < len(text):
            a = self.byte_ids[text[at]]
            if shortcut and at + 1 < len(text):
                b = self.byte_ids[text[at + 1]]
                k = self.rank.get((a, b))
                if k is not None:
                    c = self.merges[k][2]
                    l_bound = self.left.get(text[at - 1 : at + 1], self.infinity) if at else self.infinity
                    r_bound = self.right.get(text[at + 1 : at + 3], self.infinity)
                    if k < l_bound and k <= r_bound and (not guarded or self.incident.get(c, self.infinity) > k):
                        out.append(c)
                        trace.append(self.event(k, "early"))
                        at += 2
                        continue
            out.append(a)
            at += 1
        while len(out) > 1:
            rank, pos = min(
                (self.rank.get((a, b), self.infinity), i) for i, (a, b) in enumerate(zip(out, out[1:], strict=False))
            )
            if rank == self.infinity:
                break
            out[pos : pos + 2] = [self.merges[rank][2]]
            trace.append(self.event(rank, "ordered"))
        return out, trace

    def event(self, rank, mode):
        a, b, c = self.merges[rank]
        return {
            "priority": rank,
            "operation": mode,
            "left": self.spelling(a).decode("ascii"),
            "right": self.spelling(b).decode("ascii"),
            "product": self.spelling(c).decode("ascii"),
            "id": c,
        }


def challenge(blob, tokenizer, encoder):
    kind, byte_ids, merges = rules(blob)
    parents = {c: i for i, (_, _, c) in enumerate(merges)}
    reversals = sum(max(parents.get(a, -1), parents.get(b, -1)) > i for i, (a, b, _) in enumerate(merges))
    result = {"rules": len(merges), "reversals": reversals, "proposals": 0, "eligible": 0, "rejected": 0}
    # The historical shortcut operated only on byte-level pieces. The scalar
    # dictionary is still covered by the independent differential suite.
    if not kind or not reversals:
        return result
    hypothesis = Challenge(byte_ids, merges)
    proposals = hypothesis.proposals()
    result["proposals"] = len(proposals)
    rejected = []

    def replay(raw):
        text = raw.decode("ascii")
        if len(tokenizer.pre_tokenizer.pre_tokenize_str(text)) != 1:
            return None
        reference = tokenizer.encode(text, add_special_tokens=False).ids
        if len(reference) <= 1:
            return None
        ordered, ordered_trace = hypothesis.reduce(raw, False, False)
        if ordered != reference:
            return None
        candidate = encoder.encode(pa.array([text])).to_pylist()[0]
        control, control_trace = hypothesis.reduce(raw, True, False)
        guarded, _ = hypothesis.reduce(raw, True, True)
        if candidate != reference or guarded != reference:
            raise AssertionError((text, reference, candidate, guarded))
        return {
            "text": text,
            "reference": reference,
            "candidate": candidate,
            "control": control,
            "ordered_trace": ordered_trace,
            "control_trace": control_trace,
        }

    for raw in proposals:
        item = replay(raw)
        if item is None:
            continue
        result["eligible"] += 1
        if item["reference"] != item["control"]:
            rejected.append(item)
    result["rejected"] = len(rejected)
    if rejected:
        example = min(
            rejected, key=lambda e: (len(e["text"]), not e["text"].isprintable(), len(set(e["text"])), e["text"])
        )
        raw = example["text"].encode("ascii")
        deletions = [replay(raw[:i] + raw[i + 1 :]) for i in range(len(raw))]
        example["smaller_failures"] = sum(x is not None and x["reference"] != x["control"] for x in deletions)
        result["example"] = example
        result["witnesses"] = rejected
        result["rejected_inputs_sha256"] = rejected_digest(rejected)
    return result


def rejected_digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
