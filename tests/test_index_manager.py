"""增量索引差分逻辑测试（不触碰 Chroma / Ollama）"""

from src.service.index_manager import compute_changes, scan_documents


def test_compute_changes_classifies_files():
    scanned = {
        "a.txt": {"sha256": "1", "size": 10},
        "b.txt": {"sha256": "2", "size": 20},
        "c.txt": {"sha256": "3", "size": 30},
    }
    manifest = {
        "a.txt": {"sha256": "1", "size": 10},
        "b.txt": {"sha256": "old", "size": 20},
        "d.txt": {"sha256": "4", "size": 40},
    }

    changes = compute_changes(scanned, manifest)
    assert changes["unchanged"] == ["a.txt"]
    assert changes["changed"] == ["b.txt"]
    assert changes["added"] == ["c.txt"]
    assert changes["deleted"] == ["d.txt"]


def test_scan_documents_reads_supported_files(tmp_path):
    (tmp_path / "感冒.txt").write_text("感冒内容", encoding="utf-8")
    (tmp_path / "notes.md").write_text("笔记", encoding="utf-8")
    (tmp_path / "ignore.pdf").write_bytes(b"%PDF")

    scanned = scan_documents(str(tmp_path))
    assert set(scanned) == {"感冒.txt", "notes.md"}
    assert len(scanned["感冒.txt"]["sha256"]) == 64


def test_scan_documents_missing_dir_returns_empty(tmp_path):
    assert scan_documents(str(tmp_path / "missing")) == {}
