import csv
import hashlib
import json
from io import StringIO
from typing import Any, Dict, Iterator, List, Optional

import httpx
from loguru import logger

from api.db import db_client
from api.services.campaign.source_sync import (
    CampaignSourceSyncService,
    ValidationError,
    ValidationResult,
)
from api.services.storage import storage_fs
from api.services.upload_limits import CAMPAIGN_CSV
from api.utils.storage_keys import is_under_org_prefix

MAX_CAMPAIGN_CSV_BYTES = CAMPAIGN_CSV.max_bytes  # the upload form's own limit
# Memory bounds, not product limits: a contact row needs about 10 bytes. The others bound
# what the sync adds to a file: the cells padding short rows to the header's width, and
# the header names stored on every row. The byte cap alone bounds the file's own cells.
MAX_CAMPAIGN_CSV_ROWS = MAX_CAMPAIGN_CSV_BYTES // 10
MAX_CAMPAIGN_CSV_PADDED_CELLS = MAX_CAMPAIGN_CSV_BYTES // 4
MAX_CAMPAIGN_CSV_KEY_BYTES = 32 * MAX_CAMPAIGN_CSV_BYTES


async def _read_capped(response: httpx.Response, file_key: str) -> bytearray:
    """Read the body as stored, refusing it once it passes MAX_CAMPAIGN_CSV_BYTES (never loaded whole)."""
    # httpx decodes each raw read whole, per Content-Encoding token, before any cap could
    # see it: refuse an encoded object and read raw bytes, so httpx decodes nothing.
    encodings = {
        value.strip().lower()
        for value in response.headers.get_list("content-encoding", split_commas=True)
    }
    if encodings - {"identity"}:
        logger.warning(
            f"CSV file {file_key} is stored with Content-Encoding {response.headers['content-encoding']!r}"
        )
        raise ValueError("CSV file must be uploaded uncompressed")
    body = bytearray()
    async for chunk in response.aiter_raw():
        body.extend(chunk)
        if len(body) > MAX_CAMPAIGN_CSV_BYTES:
            logger.warning(
                f"CSV file {file_key} exceeds the {MAX_CAMPAIGN_CSV_BYTES} byte limit"
            )
            raise ValueError(
                f"CSV file is larger than the {MAX_CAMPAIGN_CSV_BYTES // 1048576} MB limit"
            )
    return body


def _csv_rows(csv_content: str) -> Iterator[List[str]]:
    """Yield the parsed rows one by one, reporting a malformed CSV as a ValueError."""
    try:
        yield from csv.reader(StringIO(csv_content))
    except Exception as e:
        logger.error(f"Failed to parse CSV: {e}")
        raise ValueError(f"Invalid CSV format: {str(e)}")


class CSVSyncService(CampaignSourceSyncService):
    """Implementation for CSV file synchronization"""

    GREETING_OVERRIDE_TYPE_COLUMN = "greeting_override_type"
    GREETING_OVERRIDE_TEXT_COLUMN = "greeting_override_text"
    GREETING_OVERRIDE_RECORDING_ID_COLUMN = "greeting_override_recording_id"

    @classmethod
    def _build_context_variables(
        cls, headers: List[str], row_values: List[str]
    ) -> Dict[str, Any]:
        """Convert a flat CSV row into the initial context used by a campaign call."""
        padded_row = row_values + [""] * (len(headers) - len(row_values))
        context_vars: Dict[str, Any] = dict(zip(headers, padded_row))

        override_type = (
            context_vars.pop(cls.GREETING_OVERRIDE_TYPE_COLUMN, "").strip().lower()
        )
        override_text = context_vars.pop(cls.GREETING_OVERRIDE_TEXT_COLUMN, "")
        recording_id = context_vars.pop(
            cls.GREETING_OVERRIDE_RECORDING_ID_COLUMN, ""
        ).strip()

        if override_type == "text" and override_text.strip():
            context_vars["greeting_override"] = {
                "type": "text",
                "text": override_text,
            }
        elif override_type == "audio" and recording_id:
            context_vars["greeting_override"] = {
                "type": "audio",
                "recording_id": recording_id,
            }

        return context_vars

    async def _fetch_csv_data(
        self, file_key: str, organization_id: Optional[int]
    ) -> List[List[str]]:
        """Download and parse CSV file from storage. Returns all rows including header."""
        # The key comes from the client or the campaign row: sign only the org's own files.
        if not is_under_org_prefix(file_key, "campaigns", organization_id):
            raise ValueError("Source file does not belong to your organization")

        signed_url = await storage_fs.aget_signed_url(
            file_key, expiration=3600, use_internal_endpoint=True
        )

        if not signed_url:
            raise ValueError(f"Failed to access CSV file: {file_key}")

        async with httpx.AsyncClient() as client:
            try:
                # Ask for the object as stored: _read_capped refuses any other coding.
                async with client.stream(
                    "GET", signed_url, headers={"Accept-Encoding": "identity"}
                ) as response:
                    response.raise_for_status()
                    body = await _read_capped(response, file_key)
                    # The uploader sets the stored charset, and some codecs (punycode)
                    # decode in quadratic time: always decode as UTF-8.
                    csv_content = body.decode("utf-8", errors="replace")
            except httpx.HTTPError as e:
                # The URL is presigned (a credential): log and return the key and the failure only.
                status = (
                    e.response.status_code
                    if isinstance(e, httpx.HTTPStatusError)
                    else None
                )
                logger.error(
                    f"Failed to download CSV file {file_key}: {type(e).__name__} status={status}"
                )
                raise ValueError(
                    f"Failed to download CSV file from storage ({type(e).__name__})"
                ) from None

        return self._parse_csv(csv_content)

    async def validate_source(
        self,
        source_id: str,
        organization_id: Optional[int] = None,
        *,
        require_e164: bool = True,
    ) -> ValidationResult:
        """Validate a CSV source file for campaign creation."""
        try:
            csv_data = await self._fetch_csv_data(source_id, organization_id)
        except ValueError as e:
            return ValidationResult(
                is_valid=False,
                error=ValidationError(message=str(e)),
            )

        if not csv_data or len(csv_data) < 2:
            return ValidationResult(
                is_valid=False,
                error=ValidationError(
                    message="CSV file must have a header row and at least one data row"
                ),
            )

        headers = csv_data[0]
        data_rows = csv_data[1:]

        return self.validate_source_data(headers, data_rows, require_e164=require_e164)

    async def sync_source_data(self, campaign_id: int) -> int:
        """
        Fetches data from CSV file in S3/MinIO and creates queued_runs
        """
        # Get campaign
        campaign = await db_client.get_campaign_by_id(campaign_id)
        if not campaign:
            raise ValueError(f"Campaign {campaign_id} not found")

        file_key = campaign.source_id
        csv_data = await self._fetch_csv_data(file_key, campaign.organization_id)

        if not csv_data or len(csv_data) < 2:
            logger.warning(f"No data found in CSV for campaign {campaign_id}")
            return 0

        headers = self.normalize_headers(csv_data[0])
        rows = csv_data[1:]

        # Create hash of file_key for consistent source_uuid prefix
        file_hash = hashlib.md5(file_key.encode()).hexdigest()[:8]

        # Convert to queued_runs
        queued_runs = []
        for idx, row_values in enumerate(rows, 1):
            context_vars = self._build_context_variables(headers, row_values)

            # Skip if no phone number
            if not context_vars.get("phone_number"):
                logger.debug(f"Skipping row {idx}: no phone_number")
                continue

            # Generate unique source UUID: csv_{hash(source_id)}_row_{idx}
            source_uuid = f"csv_{file_hash}_row_{idx}"

            queued_runs.append(
                {
                    "campaign_id": campaign_id,
                    "source_uuid": source_uuid,
                    "context_variables": context_vars,
                    "state": "queued",
                }
            )

        # Bulk insert
        if queued_runs:
            await db_client.bulk_create_queued_runs(queued_runs)
            logger.info(
                f"Created {len(queued_runs)} queued runs for campaign {campaign_id}"
            )

        # Update campaign total_rows
        await db_client.update_campaign(
            campaign_id=campaign_id,
            total_rows=len(queued_runs),
            source_sync_status="completed",
        )

        return len(queued_runs)

    def _parse_csv(self, csv_content: str) -> List[List[str]]:
        """Parse CSV content into rows, refusing it past the row bound or the bounds on
        what sync adds to it."""
        rows: List[List[str]] = []
        width = key_bytes_per_row = padded_cells = key_bytes = 0
        for row in _csv_rows(csv_content):
            if len(rows) == MAX_CAMPAIGN_CSV_ROWS:
                raise ValueError(f"CSV file has more than {MAX_CAMPAIGN_CSV_ROWS} rows")
            if not rows:
                # The header names as sync stores them in every row's context.
                width = len(row)
                key_bytes_per_row = len(json.dumps(self.normalize_headers(row)))
            # Sync pads a short row to the header's width; a wider row adds nothing.
            padded_cells += max(width - len(row), 0)
            if padded_cells > MAX_CAMPAIGN_CSV_PADDED_CELLS:
                raise ValueError(
                    f"CSV file has more than {MAX_CAMPAIGN_CSV_PADDED_CELLS} missing "
                    "cells in rows shorter than its header"
                )
            key_bytes += key_bytes_per_row
            if key_bytes > MAX_CAMPAIGN_CSV_KEY_BYTES:
                raise ValueError(
                    "CSV file column names, repeated on every row, take more than "
                    f"{MAX_CAMPAIGN_CSV_KEY_BYTES} bytes"
                )
            rows.append(row)
        return rows
