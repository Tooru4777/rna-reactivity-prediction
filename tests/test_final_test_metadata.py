"""Safety and profile-identity contracts for the metadata-only precursor."""

import hashlib

import pytest

from src import final_test_metadata as metadata


HEADER = "sequence,sequence_id,experiment_type,SN_filter,reactivity_0001,reactivity_error_0001\n"


def scan(tmp_path, body, **kwargs):
    source = tmp_path / "fixture.csv"
    payload = (HEADER + body).encode()
    source.write_bytes(payload)
    return metadata.scan_metadata(
        source, expected_sha256=hashlib.sha256(payload).hexdigest(),
        expected_size_bytes=len(payload), **kwargs,
    )


@pytest.mark.parametrize("chunk_size", [1, 2, 20])
def test_preserves_ordinals_duplicates_and_never_parses_targets(tmp_path, monkeypatch, chunk_size):
    original = metadata.pd.read_csv
    calls = []

    def reader(*args, **kwargs):
        calls.append(kwargs["usecols"])
        assert kwargs["usecols"] == list(metadata.COLUMNS)
        return original(*args, **kwargs)

    monkeypatch.setattr(metadata.pd, "read_csv", reader)
    profiles, receipt = scan(tmp_path,
        "AAAA,same,2A3_MaP,1,not-numeric,invalid\n"
        "CCCC,skip,DMS_MaP,0,invalid,invalid\n"
        "AAAA,same,2A3_MaP,1,invalid,invalid\n"
        "AAAA,same,DMS_MaP,1.0,invalid,invalid\n"
        "NNNN,skip,DMS_MaP,1,invalid,invalid\n"
        "GGGG,skip,unknown,1,invalid,invalid\n", chunk_size=chunk_size)
    assert calls
    assert [p.row_ordinal for p in profiles] == [0, 2, 3]
    assert receipt["eligible_profiles"] == 3
    assert receipt["eligible_unique_sequences"] == 1
    assert receipt["source_rows"] == 6
    assert receipt["reactivity_columns_parsed"] is False
    assert receipt["final_test_access_allowed"] is False
    assert receipt["eligible_final_manifest_created"] is False


def test_wrong_source_stops_before_parser(tmp_path, monkeypatch):
    source = tmp_path / "fixture.csv"
    source.write_text(HEADER)
    monkeypatch.setattr(metadata.pd, "read_csv", lambda *a, **k: pytest.fail("Must not parse"))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        metadata.scan_metadata(source, expected_sha256="0" * 64, expected_size_bytes=source.stat().st_size)


@pytest.mark.parametrize("body, message", [
    ("AAAA,,2A3_MaP,1,x,x\n", "Missing sequence_id"),
    ("AAAA,id,2A3_MaP,unknown,x,x\n", "Invalid SN_filter"),
    ("AAAA,id,2A3_MaP,1,x,x\n\nCCCC,id,DMS_MaP,1,x,x\n", "Invalid SN_filter"),
])
def test_malformed_metadata_fails_without_partial_result(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        scan(tmp_path, body, chunk_size=1)


def test_length_boundaries_and_empty_sequence(tmp_path):
    body = "".join(f"{s},id,DMS_MaP,1,x,x\n" for s in ["", "A", "C" * 206, "G" * 207, "acgu"])
    profiles, _ = scan(tmp_path, body)
    assert [p.row_ordinal for p in profiles] == [1, 2]


def test_source_mutation_during_parse_is_rejected(tmp_path, monkeypatch):
    original = metadata.pd.read_csv

    def reader(handle, **kwargs):
        for chunk in original(handle, **kwargs):
            yield chunk
        (tmp_path / "fixture.csv").write_bytes(b"modified")

    monkeypatch.setattr(metadata.pd, "read_csv", reader)
    with pytest.raises(ValueError, match="changed during"):
        scan(tmp_path, "AAAA,id,DMS_MaP,1,x,x\n")


@pytest.mark.parametrize("header", [
    HEADER.replace("sequence_id,", ""),
    HEADER.replace("sequence_id,", "sequence_id,sequence_id,"),
])
def test_missing_or_duplicate_columns_are_rejected(tmp_path, header):
    source = tmp_path / "fixture.csv"
    payload = header.encode()
    source.write_bytes(payload)
    with pytest.raises(ValueError, match="required metadata columns"):
        metadata.scan_metadata(source, expected_sha256=hashlib.sha256(payload).hexdigest(), expected_size_bytes=len(payload))
