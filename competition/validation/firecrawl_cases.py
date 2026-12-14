"""Replay documented Firecrawl captures on two Arrow layouts and both String types."""

import hashlib
import html.parser
import json
import re
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

MAX_CORPUS_BYTES = 16 << 20


def digest(data):
    return hashlib.sha256(data).hexdigest()


def row_summary(rows):
    canonical = json.dumps(rows, separators=(",", ":")).encode("ascii")
    return {"rows": len(rows), "tokens": sum(map(len, rows)), "ids_sha256": digest(canonical)}


class VisibleText(html.parser.HTMLParser):
    """Read visible HTML text, keeping inline code spans together."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = None

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden = tag

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        if tag in ("p", "div", "li", "pre", "h1", "h2", "h3", "h4", "br"):
            self.parts.append("\n")

    def handle_data(self, text):
        if self.hidden is None:
            self.parts.append(text)


def load_snapshot(path):
    with path.open("rb") as file:
        source = file.read(MAX_CORPUS_BYTES + 1)
    if len(source) > MAX_CORPUS_BYTES:
        raise ValueError(f"Firecrawl corpus exceeds {MAX_CORPUS_BYTES} bytes: {path}")
    data = json.loads(source)
    documents = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(documents, list) or not 1 <= len(documents) <= 64:
        raise ValueError(f"Expected between 1 and 64 Firecrawl documents: {path}")
    if data.get("schema") != 1 or data.get("provider") != "Firecrawl Cloud":
        raise ValueError(f"Expected a nonempty Firecrawl corpus (schema 1): {path}")
    document_ids = set()
    for item in documents:
        if not isinstance(item, dict):
            raise ValueError(f"Expected a Firecrawl document object: {path}")
        for field in ("id", "group", "url", "text", "content_sha256"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"Missing or invalid {field} in {path}")
        if item["id"] in document_ids:
            raise ValueError(f"Repeated Firecrawl document ID in {path}: {item['id']}")
        document_ids.add(item["id"])
        for field, hash_field in (("text", "content_sha256"), ("html", "html_sha256")):
            if field in item and (
                not isinstance(item[field], str) or digest(item[field].encode("utf-8")) != item.get(hash_field)
            ):
                raise ValueError(f"{field} hash mismatch for {item['id']}")
    return {"sha256": digest(source), "documents": documents}


def representations(snapshot):
    for document in snapshot["documents"]:
        metadata = {
            k: document[k] for k in ("id", "group", "url", "license", "license_url", "attribution") if k in document
        }
        yield metadata, "markdown", document["text"], document["text"]
        if document.get("html"):
            parser = VisibleText()
            parser.feed(document["html"])
            parser.close()
            yield metadata, "html", document["html"], "".join(parser.parts)


def arrow_batches(texts, dtype):
    table = pa.table({"text": pa.array([None, texts[1], *texts], type=dtype)})
    with pa.BufferOutputStream() as sink:
        pq.write_table(table, sink)
        parquet = sink.getvalue()
    reader = pq.ParquetFile(pa.BufferReader(parquet))
    sliced = reader.read().to_batches(max_chunksize=2)[1]
    control = list(reader.iter_batches(batch_size=2))[1]
    if control.column(0).offset != 0 or control.column(0).to_pylist() != texts:
        raise RuntimeError("Expected an offset-zero Parquet reader batch with the same rows")
    if sliced.column(0).offset == 0 or sliced.column(0).buffers()[0] is None or sliced.column(0).to_pylist() != texts:
        raise RuntimeError("Parquet round trip did not retain the sliced parent validity buffer")
    return {"unsliced": control, "sliced_after_null": sliced}


def tokenize_documents(snapshots, tokenizer, encoder):
    markers = {str(token): token_id for token_id, token in tokenizer.added_tokens_decoder.items() if token.special}
    if not markers:
        raise ValueError("Expected a tokenizer with a registered special-token vocabulary")
    marker_pattern = re.compile("|".join(map(re.escape, sorted(markers, key=lambda m: (-len(m), m)))))
    kwargs = {"add_special_tokens": False, "truncation": False, "padding": False, "return_attention_mask": False}
    marker_counts = Counter()
    indexed = []
    cases = []
    for snapshot in snapshots:
        for metadata, representation, text, visible in representations(snapshot):
            counts = Counter(marker_pattern.findall(visible))
            marker_counts.update(counts)
            indexed.append(
                {
                    "snapshot": snapshot["sha256"],
                    "document": metadata,
                    "representation": representation,
                    "utf8_bytes": len(text.encode("utf-8")),
                    "text_sha256": digest(text.encode("utf-8")),
                    "documented_markers": dict(sorted(counts.items())),
                }
            )
            partner = next((item["text"] for item in snapshot["documents"] if item["text"] != text), text)
            texts = [text, partner]
            stock = tokenizer(texts, **kwargs)["input_ids"]
            if tokenizer.eos_token_id is not None:
                stock = [[*row, tokenizer.eos_token_id] for row in stock]
            for dtype in (pa.string(), pa.large_string()):
                for layout, batch in arrow_batches(texts, dtype).items():
                    actual = encoder.encode(batch.column(0), tokenizer.eos_token_id).to_pylist()
                    cases.append(
                        {
                            "source": len(indexed) - 1,
                            "dtype": str(dtype),
                            "layout": layout,
                            "arrow_offset": batch.column(0).offset,
                            "stock": row_summary(stock),
                            "native": row_summary(actual),
                            "matches": stock == actual,
                            "dropped_first_row": actual == stock[1:],
                        }
                    )
    marker_results = {}
    for marker, count in sorted(marker_counts.items()):
        actual = tokenizer(marker, **kwargs)["input_ids"]
        if actual != [markers[marker]]:
            raise RuntimeError(f"Observed special marker does not encode to its registered ID: {marker!r}")
        marker_results[marker] = {"token_id": markers[marker], "occurrences": count}
    return indexed, cases, marker_results


def replay(paths, tokenizer, encoder):
    snapshots = [load_snapshot(path) for path in paths]
    sources, cases, markers = tokenize_documents(snapshots, tokenizer, encoder)
    if not all(case["matches"] for case in cases):
        raise ValueError("Web replay differs from the pinned tokenizer")
    return {
        "snapshots": [s["sha256"] for s in snapshots],
        "documents": sum(len(s["documents"]) for s in snapshots),
        "representations": len(sources),
        "checks": len(cases),
        "rows": sum(x["native"]["rows"] for x in cases),
        "token_ids": sum(x["native"]["tokens"] for x in cases),
        "sliced": sum(x["arrow_offset"] != 0 for x in cases),
        "sources": sources,
        "cases": cases,
        "markers": markers,
    }
