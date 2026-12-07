"""
Robust CSV loader for Dataset Doctor.
Handles encoding detection, 50MB file size limits, keep_default_na=False,
and returns clear, user-friendly errors on invalid or malformed files.
"""
import csv
from dataclasses import dataclass
from io import StringIO
from itertools import islice
import os
from typing import BinaryIO, Tuple
import chardet
import pandas as pd

DEFAULT_MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", str(DEFAULT_MAX_FILE_SIZE_MB)))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024  # Default 50 MB
# A record can legitimately dedicate the upload's byte budget to one field.
csv.field_size_limit(max(csv.field_size_limit(), min(MAX_FILE_SIZE_BYTES, 2**31 - 1)))


@dataclass
class DatasetLoadConfig:
    """Configuration options for loading dataset files."""
    max_file_size_mb: int = DEFAULT_MAX_FILE_SIZE_MB


class LoaderError(Exception):
    """Base class for CSV loading exceptions."""
    pass


class FileTooLargeError(LoaderError):
    """Raised when an uploaded file exceeds the maximum size limit."""
    pass


class EmptyFileError(LoaderError):
    """Raised when an uploaded file contains 0 bytes or only whitespace."""
    pass


class NoDataRowsError(LoaderError):
    """Raised when a CSV contains headers but zero data rows."""
    pass


class EncodingDetectionError(LoaderError):
    """Raised when the file encoding cannot be decoded."""
    pass


class MalformedCSVError(LoaderError):
    """Raised when the CSV syntax or structure is unparseable."""
    pass


def detect_encoding(raw_bytes: bytes) -> str:
    """
    Detects encoding using UTF-8 test first, falling back to chardet and latin-1.
    """
    # 1. Quick check for valid UTF-8
    try:
        raw_bytes[:65536].decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass

    # 2. Use chardet on a sample
    sample = raw_bytes[:65536]
    detected = chardet.detect(sample)
    encoding = detected.get("encoding")
    confidence = detected.get("confidence", 0.0)

    if encoding and confidence > 0.6:
        try:
            sample.decode(encoding)
            return encoding
        except (UnicodeDecodeError, LookupError):
            pass

    # 3. Fallback to latin-1 (guaranteed single-byte fallback for Western European)
    try:
        sample.decode("latin-1")
        return "latin-1"
    except Exception:
        raise EncodingDetectionError("Could not determine file character encoding. Please provide a UTF-8 or Latin-1 encoded CSV.")


def load_csv(
    file_input: bytes | BinaryIO | str,
    filename: str = "dataset.csv",
    max_size: int = MAX_FILE_SIZE_BYTES,
    config: "DatasetLoadConfig | None" = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Loads and validates a CSV file into a pandas DataFrame.
    
    Rules:
    - Enforces max_size limit (default 50 MB).
    - Uses keep_default_na=False to avoid pandas silently converting 'NA' to NaN.
    - Guesses encoding (UTF-8, detected, or Latin-1).
    - Detects delimiter when non-standard (e.g. semicolon, tab).
    - Catches empty files and header-only files with clear exceptions.
    """
    if config is not None:
        max_size = config.max_file_size_mb * 1024 * 1024
    if max_size < 0:
        raise ValueError("max_size must be nonnegative")
    # Normalize to bytes
    if isinstance(file_input, bytes):
        raw_bytes = file_input
    elif hasattr(file_input, "read"):
        raw_bytes = file_input.read(min(1024 * 1024, max_size + 1))
        while raw_bytes and len(raw_bytes) <= max_size:
            chunk = file_input.read(min(1024 * 1024, max_size + 1 - len(raw_bytes)))
            if not chunk:
                break
            if isinstance(raw_bytes, bytes):
                raw_bytes = bytearray(raw_bytes)
            raw_bytes.extend(chunk)
    elif isinstance(file_input, str):
        # Could be path or text
        with open(file_input, "rb") as f:
            raw_bytes = f.read(max_size + 1)
    else:
        raise LoaderError(f"Unsupported input type: {type(file_input)}")

    # 1. Size check
    size_bytes = len(raw_bytes)
    if size_bytes > max_size:
        max_mb = max_size / (1024 * 1024)
        raise FileTooLargeError(
            f"File '{filename}' exceeds the maximum allowed size of {max_mb:.0f} MB."
        )

    # 2. Empty check
    if size_bytes == 0 or len(raw_bytes.strip()) == 0:
        raise EmptyFileError(f"File '{filename}' is empty (0 bytes).")

    # 3. Encoding detection
    encoding = detect_encoding(raw_bytes)

    # 4. Decode full text
    try:
        text_content = raw_bytes.decode(encoding)
    except UnicodeDecodeError as e:
        # If detected encoding failed on full file, try latin-1
        try:
            text_content = raw_bytes.decode("latin-1")
            encoding = "latin-1"
        except Exception:
            raise EncodingDetectionError(f"Failed to decode '{filename}' with {encoding}: {e}")

    # Check for empty lines only
    if not text_content.strip():
        raise EmptyFileError(f"File '{filename}' contains only whitespace or blank lines.")
    if "\x00" in text_content:
        raise MalformedCSVError(f"File '{filename}' contains an unexpected NUL character.")

    # Validate logical records before pandas can infer an implicit index.
    try:
        stream = StringIO(text_content.removeprefix("\ufeff"), newline="")
        delimiter = ","
        best_score = None
        for candidate in (",", ";", "\t"):
            stream.seek(0)
            reader = csv.reader(stream, delimiter=candidate, strict=True)
            try:
                header = next((row for row in reader if row), [])
                if len(header) < 2:
                    continue
                matching = mismatching = 0
                for row in islice((row for row in reader if row), 4):
                    if len(row) == len(header):
                        matching += 1
                    else:
                        mismatching += 1
            except csv.Error:
                continue
            score = (matching, -mismatching)
            if best_score is None or score > best_score:
                delimiter = candidate
                best_score = score
        stream.seek(0)
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next((row for row in reader if row), [])
        names = [name.strip() for name in header]
        if not names or any(not name for name in names):
            raise MalformedCSVError(f"File '{filename}' has a missing column name in the header.")
        if len(names) != len(set(names)):
            raise MalformedCSVError(f"File '{filename}' has duplicate column names in the header.")
        for record in reader:
            if record and len(record) != len(header):
                raise MalformedCSVError(
                    f"File '{filename}', record ending at line {reader.line_num}: "
                    f"expected {len(header)} fields but found {len(record)}. "
                    "Use a delimiter for each field and quote values containing delimiters."
                )
        stream.seek(0)
        df = pd.read_csv(
            stream,
            sep=delimiter,
            keep_default_na=False,
            encoding=encoding,
            on_bad_lines="error"
        )
    except MalformedCSVError:
        raise
    except pd.errors.EmptyDataError:
        raise EmptyFileError(f"File '{filename}' contains no parseable data.")
    except Exception as e:
        raise MalformedCSVError(f"Could not parse CSV in '{filename}': {e}")

    # 6. Check for header-only (0 rows)
    if len(df) == 0:
        raise NoDataRowsError(
            f"File '{filename}' contains header columns ({list(df.columns)}) but zero data rows."
        )

    metadata = {
        "filename": filename,
        "size_bytes": size_bytes,
        "encoding": encoding,
        "delimiter": delimiter,
        "rows": len(df),
        "columns": len(df.columns),
    }

    return df, metadata
