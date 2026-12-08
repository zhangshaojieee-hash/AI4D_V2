import json
import struct

import pytest

from ai4d.correction_verify import _read_glb, verify_correction_assets


def _write_glb(path, document, binary=b"\0\0\0\0"):
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(encoded), b"JSON") + encoded + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def test_read_glb_rejects_declared_length_mismatch(tmp_path):
    path = tmp_path / "bad.glb"
    _write_glb(path, {"asset": {"version": "2.0"}})
    data = bytearray(path.read_bytes())
    struct.pack_into("<I", data, 8, len(data) + 4)
    path.write_bytes(data)

    with pytest.raises(ValueError, match="declared length"):
        _read_glb(path)


def test_verifier_rejects_candidate_marker_mismatch(tmp_path):
    document = {
        "asset": {"version": "2.0"}, "buffers": [{"byteLength": 4}],
        "bufferViews": [], "accessors": [], "nodes": [], "meshes": [],
        "scenes": [{"nodes": []}],
    }
    source = tmp_path / "source.glb"
    candidate_glb = tmp_path / "candidate.glb"
    _write_glb(source, document)
    _write_glb(candidate_glb, document)
    candidate = tmp_path / "structure_candidate.json"
    candidate.write_text(json.dumps({"parts": [], "joints": [{"id": "joint_1", "axis": [0, 0, 1], "origin_mm": [0, 0, 0]}]}))

    with pytest.raises(ValueError, match="marker count mismatch"):
        verify_correction_assets(source, candidate_glb, None, candidate)
