"""Build a bounded keyless Firecrawl corpus of public Gemma documentation."""

import argparse
import hashlib
import http.client
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from firecrawl_corpus import API_PATH, MAX_RESPONSE_BYTES, Source, parse_scrape, request_json, source_address

LICENSE_URL = "https://github.com/google-gemma/docs/blob/main/LICENSE"
DOMAIN = "gemma.ai"
BASE = f"https://{DOMAIN}/get-started/"
SOURCES = (
    Source(
        "gemma-prompt-formatting",
        "gemma-controls",
        BASE + "prompt-formatting/",
        "Apache-2.0",
        LICENSE_URL,
        "Google Gemma documentation contributors",
    ),
    Source(
        "gemma-function-calling",
        "gemma-tool-markup",
        BASE + "capabilities/function-calling/",
        "Apache-2.0",
        LICENSE_URL,
        "Google Gemma documentation contributors",
    ),
    Source(
        "gemma-thinking",
        "gemma-reasoning-markup",
        BASE + "capabilities/thinking/",
        "Apache-2.0",
        LICENSE_URL,
        "Google Gemma documentation contributors",
    ),
    Source(
        "gemma-text-generation",
        "gemma-role-markup",
        BASE + "capabilities/text/",
        "Apache-2.0",
        LICENSE_URL,
        "Google Gemma documentation contributors",
    ),
)
SEARCH_PATH = "/v2/search"
SEARCH_QUERY = "site:gemma.ai/get-started Gemma 4 prompt formatting control tokens function calling thinking"
STOP_STATUSES = {401, 402, 429}


def make_receipt(path):
    return {
        "endpoint": path,
        "keyless": True,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": None,
    }


def record_response(receipt, status, body):
    receipt.update(status=status)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("response exceeded byte limit")
    receipt["response_sha256"] = hashlib.sha256(body).hexdigest()


def search_sources():
    receipt = make_receipt(SEARCH_PATH)
    receipt.update(query=SEARCH_QUERY, include_domains=[DOMAIN])
    allowlist = {source_address(source.url): source for source in SOURCES}
    discovered = []
    try:
        status, body = request_json(
            SEARCH_PATH,
            {
                "query": SEARCH_QUERY,
                "limit": 5,
                "sources": [{"type": "web"}],
                "includeDomains": [DOMAIN],
                "timeout": 15000,
            },
        )
        record_response(receipt, status, body)
        if status != 200:
            raise ValueError(f"Firecrawl HTTP {status}")
        payload = json.loads(body)
        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise ValueError("search returned no successful data")
        data = payload.get("data")
        results = data.get("web") if isinstance(data, dict) else data
        if not isinstance(results, list):
            raise ValueError("search returned no web result list")
        receipt.update(results_returned=len(results), accepted_sources=[])
        # Reconstruct fixed known URLs from the allowlist. A hit can never add a new fetch target.
        for rank, result in enumerate(results, start=1):
            url = result.get("url") if isinstance(result, dict) else None
            try:
                source = allowlist.get(source_address(url)) if isinstance(url, str) else None
            except ValueError:
                continue
            if source is not None and source not in discovered:
                discovered.append(source)
                receipt["accepted_sources"].append({"id": source.id, "rank": rank, "url": source.url})
    except (OSError, http.client.HTTPException, UnicodeError, ValueError) as error:
        receipt["error"] = str(error)
    return discovered, receipt


def scrape_source(source, selection):
    receipt = make_receipt(API_PATH)
    receipt.update(
        id=source.id,
        requested_url=source.url,
        selection=selection,
        requested_formats=["markdown", "html"],
    )
    try:
        status, body = request_json(
            API_PATH,
            {
                "url": source.url,
                "formats": [{"type": "markdown"}, {"type": "html"}],
                "onlyMainContent": True,
                "timeout": 15000,
            },
        )
        record_response(receipt, status, body)
        if status != 200:
            raise ValueError(f"Firecrawl HTTP {status}")
        document, details = parse_scrape(source, body)
        receipt.update(details)
        html = json.loads(body)["data"].get("html")
        if isinstance(html, str) and html.strip():
            html_sha256 = hashlib.sha256(html.encode("utf-8")).hexdigest()
            document.update(html=html, html_sha256=html_sha256)
            receipt["html_sha256"] = html_sha256
        else:
            receipt["html_unavailable"] = True
        return document, receipt
    except (OSError, http.client.HTTPException, UnicodeError, ValueError) as error:
        receipt["error"] = str(error)
        return None, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New local JSON corpus file")
    parser.add_argument("--limit", type=int, choices=(1, 2, 3), default=2, help="Maximum keyless scrape calls")
    parser.add_argument("--fixed-links", action="store_true", help="Skip search and use the documented source URLs")
    args = parser.parse_args()
    try:
        file_descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        parser.error(f"could not open a new output path ({error.strerror})")

    documents, receipts = [], []
    with os.fdopen(file_descriptor, "w", encoding="utf-8") as output:
        if args.fixed_links:
            discovered, search = [], {"skipped": True, "reason": "explicit fixed-link mode"}
        else:
            discovered, search = search_sources()
        stopped = search.get("status") in STOP_STATUSES
        if not stopped:
            sources = list(dict.fromkeys((*discovered, *SOURCES)))
            for source in sources[: args.limit]:
                selection = "search" if source in discovered else "fixed public allowlist"
                document, receipt = scrape_source(source, selection)
                receipts.append(receipt)
                if document is not None:
                    documents.append(document)
                if receipt["status"] in STOP_STATUSES:
                    stopped = True
                    break
        result = {
            "schema": 1,
            "provider": "Firecrawl Cloud",
            "search": search,
            "documents": documents,
            "receipts": receipts,
            "stopped_on_status": stopped,
        }
        json.dump(result, output, ensure_ascii=True, indent=2)
        output.write("\n")
    print(  # noqa: T201
        json.dumps(
            {
                "output": str(args.output),
                "search_status": search.get("status"),
                "search_matches": len(discovered),
                "sources": [document["id"] for document in documents],
                "scrape_statuses": [receipt["status"] for receipt in receipts],
                "stopped": stopped,
            }
        )
    )
    return 0 if len(documents) == args.limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
