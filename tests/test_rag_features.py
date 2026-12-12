"""RAG 增强：病种识别与父子块扩展的轻量测试"""

from config.app_config import APP_CONFIG
from src.service.vector_store import VectorStoreManager


def test_detect_disease_from_filename(tmp_path, monkeypatch):
    (tmp_path / "感冒.txt").write_text("内容", encoding="utf-8")
    (tmp_path / "高血压.txt").write_text("内容", encoding="utf-8")
    monkeypatch.setattr(APP_CONFIG, "disease_dir", str(tmp_path))
    monkeypatch.setattr(APP_CONFIG, "chroma_persist_dir", str(tmp_path / "db"))

    vm = VectorStoreManager()
    assert vm.detect_disease("感冒了怎么办") == "感冒"
    assert vm.detect_disease("高血压诊断标准") == "高血压"
    assert vm.detect_disease("帮我写代码") is None
