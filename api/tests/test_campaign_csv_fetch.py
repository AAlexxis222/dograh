"""A presigned storage URL is a credential: a failed CSV download never logs or returns it (VOZ-N0-47)."""

import csv as stdlib_csv
import gzip
import json
import logging
from contextlib import contextmanager, suppress
from io import StringIO
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from loguru import logger
from pydantic import ValidationError

from api.routes.s3_signed_url import PresignedUploadUrlRequest
from api.services.campaign.sources import csv as csv_module
from api.services.campaign.sources.csv import CSVSyncService

SECRET = "X-Amz-Signature=0123456789abcdef"
SIGNED = f"http://minio:9000/voice-audio/campaigns/7/contacts.csv?X-Amz-Expires=3600&{SECRET}"
_REQUEST = httpx.Request("GET", SIGNED)
_REAL_CLIENT = httpx.AsyncClient


@contextmanager
def storage_serving(handler):
    """Serve SIGNED through a real httpx client over a mock transport (so streamed reads run for real)."""
    # logging_config.py keeps httpx at WARNING in the app (its INFO request line carries the URL, VOZ-N0-44).
    httpx_log = logging.getLogger("httpx")
    previous_level = httpx_log.level
    httpx_log.setLevel(logging.WARNING)
    try:
        with (
            patch("api.services.campaign.sources.csv.storage_fs") as storage,
            patch(
                "api.services.campaign.sources.csv.httpx.AsyncClient",
                side_effect=lambda *a, **k: _REAL_CLIENT(
                    transport=httpx.MockTransport(handler)
                ),
            ),
        ):
            storage.aget_signed_url = AsyncMock(return_value=SIGNED)
            yield
    finally:
        httpx_log.setLevel(previous_level)


def _unreachable(request):
    raise httpx.ConnectError(f"connection refused for {SIGNED}", request=request)


def _refused(request):
    return httpx.Response(403, request=request)


@pytest.mark.parametrize(
    "handler", [_unreachable, _refused], ids=["unreachable", "refused"]
)
async def test_a_failed_csv_download_never_logs_or_returns_the_presigned_url(handler):
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG", format="{message}")
    try:
        with storage_serving(handler):
            with pytest.raises(ValueError) as raised:
                await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    finally:
        logger.remove(sink)
    assert SECRET not in "\n".join(lines)
    assert SECRET not in str(raised.value)
    assert (
        raised.value.__suppress_context__
    )  # raised "from None": the httpx error is not chained
    assert any("campaigns/7/contacts.csv" in line for line in lines)


@pytest.mark.parametrize(
    ("file_key", "organization_id"),
    [
        ("transcripts/9.txt", 5),
        ("campaigns/50/contacts.csv", 5),
        ("campaigns/5/a.csv", None),
    ],
    ids=["other-prefix", "other-org", "no-org"],
)
async def test_a_source_outside_the_callers_org_is_rejected_before_signing(
    file_key, organization_id
):
    with patch("api.services.campaign.sources.csv.storage_fs") as storage:
        storage.aget_signed_url = AsyncMock()
        result = await CSVSyncService().validate_source(file_key, organization_id)

    assert not result.is_valid
    assert result.error.message == "Source file does not belong to your organization"
    storage.aget_signed_url.assert_not_awaited()


CAP = 64
CHUNK = 16


class _StoredObject(httpx.AsyncByteStream):
    """An object served as a real transport serves it: raw and streamed, never pre-read.

    httpx.Response(content=...) reads its body at construction, which a real transport never does.
    """

    def __init__(self, body: bytes):
        self.chunks = [body[i : i + CHUNK] for i in range(0, len(body), CHUNK)]
        self.pulled = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.pulled += 1
            yield chunk

    async def aclose(self):
        self.closed = True

    def serve(self, headers: dict[str, str] | None = None):
        return lambda request: httpx.Response(200, headers=headers, stream=self)


async def test_an_oversized_csv_is_refused_while_it_streams(monkeypatch):
    monkeypatch.setattr(csv_module, "MAX_CAMPAIGN_CSV_BYTES", CAP)
    stored = _StoredObject(b"x" * 10_240)  # 10 KB in 16-byte chunks, no Content-Length
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG", format="{message}")
    try:
        with storage_serving(stored.serve()):
            with pytest.raises(ValueError) as raised:
                await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    finally:
        logger.remove(sink)
    assert "larger than the" in str(raised.value)
    assert "MB limit" in str(raised.value)
    # the read stopped; the object was not loaded
    assert stored.pulled <= CAP // CHUNK + 1
    assert SECRET not in str(raised.value)
    assert SECRET not in "\n".join(lines)


async def test_a_csv_at_the_cap_is_parsed(monkeypatch):
    monkeypatch.setattr(csv_module, "MAX_CAMPAIGN_CSV_BYTES", CAP)
    header = "name,phone\n"
    row = "José,+34600000000\n"
    text = header + row + "x" * (CAP - len((header + row).encode()) - 1) + "\n"
    body = text.encode("utf-8")
    assert len(body) == CAP and len(body) > len(text)  # exactly at the cap, multi-byte
    with storage_serving(_StoredObject(body).serve()):
        rows = await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    assert rows == list(stdlib_csv.reader(StringIO(text)))
    assert rows[1][0] == "José"


@pytest.mark.parametrize("encoding", ["gzip", "gzip, gzip"], ids=["gzip", "gzip-gzip"])
async def test_a_compressed_csv_is_refused_before_its_body_is_read(encoding):
    # httpx would decode a stored Content-Encoding whole, read by read, before any cap check.
    body = b"name,phone\nJose,+34600000000\n"
    for _ in encoding.split(","):
        body = gzip.compress(body)
    stored = _StoredObject(body)
    with (
        storage_serving(stored.serve({"Content-Encoding": encoding})),
        pytest.raises(ValueError) as raised,
    ):
        await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    assert str(raised.value) == "CSV file must be uploaded uncompressed"
    assert stored.pulled == 0


async def test_an_identity_encoded_csv_is_parsed():
    stored = _StoredObject(b"name,phone\nJose,+34600000000\n")
    with storage_serving(stored.serve({"Content-Encoding": "identity"})):
        rows = await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    assert rows == [["name", "phone"], ["Jose", "+34600000000"]]


async def test_the_csv_is_requested_unencoded_from_the_presigned_url():
    # A server or proxy that compresses on request would answer with a refused coding.
    seen: list[httpx.Request] = []
    serve = _StoredObject(b"name,phone\nJose,+34600000000\n").serve()

    def handler(request):
        seen.append(request)
        return serve(request)

    with storage_serving(handler):
        await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    [request] = seen
    async with _REAL_CLIENT() as client:
        default = client.build_request("GET", SIGNED)
    assert request.method == "GET" and request.url == default.url
    assert set(request.headers) == set(default.headers)  # no header added
    assert request.headers["accept-encoding"] == "identity"


@pytest.mark.parametrize("charset", ["iso-8859-1", "punycode", "zlib"])
async def test_a_declared_charset_is_ignored_and_the_csv_is_decoded_as_utf8(charset):
    # The uploader sets the stored Content-Type: its charset must not pick the codec.
    body = "name,phone\nJosé,+34600000000\n".encode() + b"\xff,+34600000001\n"
    stored = _StoredObject(body)
    with storage_serving(
        stored.serve({"Content-Type": f"text/csv; charset={charset}"})
    ):
        rows = await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    assert rows == [
        ["name", "phone"],
        ["José", "+34600000000"],
        ["\ufffd", "+34600000001"],
    ]


@pytest.mark.parametrize("size", [CAP, CAP + 1], ids=["read", "refused"])
async def test_the_streamed_response_is_closed_after_the_read(monkeypatch, size):
    monkeypatch.setattr(csv_module, "MAX_CAMPAIGN_CSV_BYTES", CAP)
    stored = _StoredObject(b"x" * size)
    with storage_serving(stored.serve()), suppress(ValueError):
        await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv", 7)
    assert stored.closed


async def test_validate_source_reports_an_oversized_csv_as_invalid(monkeypatch):
    monkeypatch.setattr(csv_module, "MAX_CAMPAIGN_CSV_BYTES", CAP)
    with storage_serving(_StoredObject(b"x" * 10_240).serve()):
        result = await CSVSyncService().validate_source("campaigns/7/x.csv", 7)
    assert result.is_valid is False
    assert "MB limit" in result.error.message


ROW_BOUND = csv_module.MAX_CAMPAIGN_CSV_BYTES // 10  # a contact row needs ~10 bytes


async def test_validate_source_refuses_a_csv_with_more_rows_than_the_bound():
    # Under the byte cap, but every newline would become a list held by the API worker.
    stored = _StoredObject(b"\n" * (ROW_BOUND + 1))
    with storage_serving(stored.serve()):
        result = await CSVSyncService().validate_source("campaigns/7/x.csv", 7)
    assert result.is_valid is False
    assert result.error.message == f"CSV file has more than {ROW_BOUND} rows"


def test_a_csv_at_the_row_bound_is_parsed_in_order():
    text = "phone_number\n" + "".join(f"{i}\n" for i in range(ROW_BOUND - 1))
    rows = CSVSyncService()._parse_csv(text)
    assert len(rows) == ROW_BOUND
    assert rows[0] == ["phone_number"]
    assert rows[1] == ["0"] and rows[-1] == [str(ROW_BOUND - 2)]


def test_a_csv_of_phone_numbers_that_fills_the_byte_cap_is_parsed():
    header, row = "phone_number\n", "+34600000000\n"  # 13-byte contact rows
    count = (csv_module.MAX_CAMPAIGN_CSV_BYTES - len(header)) // len(row)
    rows = CSVSyncService()._parse_csv(header + row * count)
    assert len(rows) == count + 1
    assert rows[0] == ["phone_number"] and rows[-1] == ["+34600000000"]


# What sync adds to a file: the cells it pads short rows with, the names it repeats per row.
PADDED_CELLS = csv_module.MAX_CAMPAIGN_CSV_BYTES // 4
KEY_BYTES = 32 * csv_module.MAX_CAMPAIGN_CSV_BYTES
PADDING_REFUSED = f"CSV file has more than {PADDED_CELLS} missing cells in rows shorter than its header"
KEYS_REFUSED = (
    f"CSV file column names, repeated on every row, take more than {KEY_BYTES} bytes"
)


def test_a_ten_column_csv_of_short_values_that_fills_the_byte_cap_is_parsed():
    header = "phone_number,first,last,email,city,country,company,title,tag,lang\n"
    row = "+34600000000,Maria,Garcia Lopez,maria.garcia@example.com,Madrid,ES,Acme SL,CEO,VIP,a\n"
    count = (csv_module.MAX_CAMPAIGN_CSV_BYTES - len(header)) // len(row)
    rows = CSVSyncService()._parse_csv(header + row * count)
    assert len(rows) == count + 1 and count * 10 > 1_200_000
    assert rows[0][0] == "phone_number" and rows[-1] == row.rstrip("\n").split(",")


def test_a_sparse_export_of_60_columns_is_parsed():
    # A CRM export: five filled columns and 55 empty ones, about half the byte cap.
    crm = ",".join(f"crm_field_{i}" for i in range(55))
    header = f"phone_number,first_name,last_name,email,company,{crm}\n"
    contacts = 45_000
    text = header + "".join(
        f"+346{i:08d},Maria,Garcia,maria{i}@example.com,Acme SL" + "," * 55 + "\n"
        for i in range(contacts)
    )
    assert len(text) < csv_module.MAX_CAMPAIGN_CSV_BYTES
    rows = CSVSyncService()._parse_csv(text)
    assert len(rows) == contacts + 1 and len(rows[-1]) == 60


def test_a_rectangular_csv_of_short_empty_cells_is_parsed():
    # Sync pads nothing in a rectangular file: the byte cap bounds its cells.
    count = PADDED_CELLS // 10 + 1
    rows = CSVSyncService()._parse_csv(",,,,,,,,,\n" * count)
    assert len(rows) == count and rows[-1] == [""] * 10


def test_rows_wider_than_the_header_cost_no_padding():
    # Nine cells past the header's width per row, more in all than the padding bound.
    header = ",".join(["phone_number"] + [f"c{i}" for i in range(9)]) + "\n"
    count = PADDED_CELLS // 9 + 1
    wide = header + ("+34600000000" + "," * 18 + "\n") * count
    assert len(wide) < csv_module.MAX_CAMPAIGN_CSV_BYTES
    assert len(CSVSyncService()._parse_csv(wide)) == count + 1
    # Nor do they offset the padding of blank rows past the bound.
    blank = "\n" * (PADDED_CELLS // 10 + 1)
    assert len(wide + blank) < csv_module.MAX_CAMPAIGN_CSV_BYTES
    with pytest.raises(ValueError) as raised:
        CSVSyncService()._parse_csv(wide + blank)
    assert str(raised.value) == PADDING_REFUSED


def test_a_wide_header_over_blank_rows_past_the_padding_bound_is_refused():
    # Sync pads every row to the header's width, so a blank row costs that width.
    width = 2**17
    text = ",".join(["a"] * width) + "\n" + "\n" * (PADDED_CELLS // width + 1)
    assert len(text) < csv_module.MAX_CAMPAIGN_CSV_BYTES
    with pytest.raises(ValueError) as raised:
        CSVSyncService()._parse_csv(text)
    assert str(raised.value) == PADDING_REFUSED


@pytest.mark.parametrize(
    ("char", "count"), [("a", 72), ("\x01", 12)], ids=["ascii", "escaped"]
)
def test_long_header_names_repeated_past_the_key_bound_are_refused(char, count):
    # Sync stores every name, as json.dumps writes it, in every row's context.
    names = ["phone_number"] + [f"{i:02d}{char * 131_000}" for i in range(count)]
    allowed = KEY_BYTES // len(json.dumps(names))  # parsed rows, header included

    def csv_of(parsed_rows):
        phones = "".join(f"+346{i:08d}\n" for i in range(parsed_rows - 1))
        return ",".join(names) + "\n" + phones

    assert 30 < allowed < 40
    assert len(csv_of(allowed + 1).encode()) < csv_module.MAX_CAMPAIGN_CSV_BYTES
    assert len(CSVSyncService()._parse_csv(csv_of(allowed))) == allowed
    with pytest.raises(ValueError) as raised:
        CSVSyncService()._parse_csv(csv_of(allowed + 1))
    assert str(raised.value) == KEYS_REFUSED


def test_the_read_cap_matches_the_upload_limit():
    limit = csv_module.MAX_CAMPAIGN_CSV_BYTES
    PresignedUploadUrlRequest(file_name="a.csv", file_size=limit)
    with pytest.raises(ValidationError):
        PresignedUploadUrlRequest(file_name="a.csv", file_size=limit + 1)
