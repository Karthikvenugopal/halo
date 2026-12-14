"""Collect a bounded, source-attributed Markdown corpus with Firecrawl Cloud."""

import argparse
import hashlib
import http.client
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

API_HOST = "api.firecrawl.dev"
API_PATH = "/v2/scrape"
MAX_RESPONSE_BYTES = 1_000_000
MDN_ROOT = "https://developer.mozilla.org"
JS_REFERENCE = "docs/Web/JavaScript/Reference/Global_Objects"
MDN_LICENSE = "CC-BY-SA-2.5 (prose), CC0-1.0 or MIT (code examples)"
MDN_LICENSE_URL = f"{MDN_ROOT}/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license"
MEDIAWIKI_LICENSE_URL = "https://www.mediawiki.org/wiki/Project:Copyrights"


class Source(NamedTuple):
    id: str
    group: str
    url: str
    license: str
    license_url: str
    attribution: str


def mdn_page(page_id, group, locale, topic):
    return Source(
        f"mdn-{page_id}-{locale.lower()}",
        group,
        f"{MDN_ROOT}/{locale}/{JS_REFERENCE}/{topic}",
        MDN_LICENSE,
        MDN_LICENSE_URL,
        "Mozilla Contributors",
    )


def mediawiki_formatting(locale):
    return Source(
        f"mediawiki-formatting-{locale}",
        locale,
        f"https://www.mediawiki.org/wiki/Help:Formatting/{locale}",
        "CC0-1.0",
        MEDIAWIKI_LICENSE_URL,
        "MediaWiki contributors",
    )


SOURCES = (
    mdn_page("typed-array", "en-code", "en-US", "TypedArray"),
    mdn_page("string-normalize", "ja", "ja", "String/normalize"),
    mdn_page("string-normalize", "zh", "zh-CN", "String/normalize"),
    mediawiki_formatting("ar"),
    mediawiki_formatting("he"),
    mdn_page("segmenter", "en-code", "en-US", "Intl/Segmenter"),
    mdn_page("segmenter", "ja", "ja", "Intl/Segmenter"),
    mdn_page("segmenter", "zh", "zh-CN", "Intl/Segmenter"),
)


def request_json(path, payload, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    connection = http.client.HTTPSConnection(API_HOST, timeout=20)
    try:
        connection.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers)
        with connection.getresponse() as response:
            response_body = response.read(MAX_RESPONSE_BYTES + 1) if response.status == 200 else b""
            return response.status, response_body
    finally:
        connection.close()


def request_scrape(source, key):
    return request_json(
        API_PATH,
        {"url": source.url, "formats": [{"type": "markdown"}], "onlyMainContent": True, "timeout": 15000},
        key,
    )


def source_address(url):
    parts = urlsplit(url)
    return parts.scheme, parts.netloc, unquote(parts.path).rstrip("/"), parts.query


def parse_scrape(source, body):
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("response exceeded byte limit")

    response = json.loads(body)
    data = response.get("data") if isinstance(response, dict) and response.get("success") is True else None
    if not isinstance(data, dict) or not isinstance(data.get("metadata"), dict):
        raise ValueError("response did not contain scrape metadata")

    text = data.get("markdown")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("response did not contain Markdown")

    metadata = data["metadata"]
    status = metadata.get("statusCode")
    if status != 200 or metadata.get("error"):
        raise ValueError("source did not return a successful page")

    source_url = metadata.get("url") or metadata.get("sourceURL")
    if not isinstance(source_url, str) or source_address(source_url) != source_address(source.url):
        raise ValueError("source redirected outside the allowlisted page")

    content_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document = {**source._asdict(), "text": text, "content_sha256": content_sha256}
    return document, {
        "source_url": source_url,
        "status_code": status,
        "content_sha256": content_sha256,
        "response_sha256": hashlib.sha256(body).hexdigest(),
    }


def collect_source(source, key):
    receipt = {"id": source.id, "requested_url": source.url, "keyless": key is None, "attempts": 0, "api_statuses": []}
    document = None
    try:
        attempts = 1 if key is None else 2
        for attempt in range(attempts):
            receipt["attempts"] += 1
            status, body = request_scrape(source, key)
            receipt["api_statuses"].append(status)
            if status == 200:
                document, details = parse_scrape(source, body)
                receipt.update(details)
                break
            if 500 <= status < 600 and attempt + 1 < attempts:
                time.sleep(1)
                continue
            receipt["error"] = f"Firecrawl HTTP {status}"
    except (OSError, http.client.HTTPException):
        receipt["error"] = "Firecrawl connection failed"
    except (UnicodeError, json.JSONDecodeError):
        receipt["error"] = "Firecrawl returned invalid JSON or UTF-8"
    except ValueError as error:
        receipt["error"] = str(error)
    receipt["fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return document, receipt


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New local JSON corpus path")
    parser.add_argument("--keyless", action="store_true", help="Use Firecrawl's free IP-limited API without a key")
    parser.add_argument("--limit", type=int, choices=range(1, len(SOURCES) + 1), default=len(SOURCES))
    args = parser.parse_args()
    key = None if args.keyless else os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not args.keyless and not key:
        parser.error("set FIRECRAWL_API_KEY or pass --keyless")

    try:
        output_fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        parser.error(f"could not open a new output file ({error.strerror})")

    documents, receipts = [], []
    with os.fdopen(output_fd, "w", encoding="utf-8") as output:
        for source in SOURCES[: args.limit]:
            document, receipt = collect_source(source, key)
            receipts.append(receipt)
            if document:
                documents.append(document)
            else:
                logger.error("%s failed (%s)", source.id, receipt["error"])
            if any(status in (401, 402, 429) for status in receipt["api_statuses"]):
                break

        json.dump(
            {"schema": 1, "provider": "Firecrawl Cloud", "documents": documents, "receipts": receipts},
            output,
            ensure_ascii=True,
            indent=2,
        )
        output.write("\n")

    logger.info("Collected %d of %d pages. Corpus and receipts saved to %s.", len(documents), args.limit, args.output)
    return 0 if len(documents) == args.limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
