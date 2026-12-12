"""
增量索引管理器 — 基于文件 sha256 的差分同步

流程:
  1. 扫描 data/disease/ 计算 sha256
  2. 与 index_manifest.json 对比（新增/修改/删除/未变）
  3. 仅对新增/修改文件重新分块 + embedding，删除文件清理对应向量
  4. 索引指纹（embedding / 分块参数）变化时全量重建
  5. 原子写回 manifest

命令入口: python -m src.ingest [--rebuild] [--force]
"""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone

from config.app_config import APP_CONFIG
from src.service.document_loader import DocumentLoader
from src.service.vector_store import VectorStoreManager
from src.utils.logger_config import logger

MANIFEST_VERSION = 1
SUPPORTED_EXTENSIONS = {".txt", ".md", ".mdx"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            digest.update(block)
    return digest.hexdigest()


def scan_documents(disease_dir: str) -> dict:
    """扫描文档目录，返回 {filename: {sha256, size}}"""
    scanned = {}
    if not os.path.isdir(disease_dir):
        return scanned
    for filename in sorted(os.listdir(disease_dir)):
        if os.path.splitext(filename)[1].lower() not in SUPPORTED_EXTENSIONS:
            continue
        path = os.path.join(disease_dir, filename)
        if not os.path.isfile(path):
            continue
        scanned[filename] = {
            "sha256": _sha256_file(path),
            "size": os.path.getsize(path),
        }
    return scanned


def compute_changes(scanned: dict, manifest_files: dict) -> dict:
    """
    对比扫描结果与 manifest，返回 added/changed/deleted/unchanged 文件名列表。
    """
    scanned_names = set(scanned)
    manifest_names = set(manifest_files)
    added = sorted(scanned_names - manifest_names)
    deleted = sorted(manifest_names - scanned_names)
    changed = sorted(
        name
        for name in scanned_names & manifest_names
        if scanned[name].get("sha256") != manifest_files[name].get("sha256")
    )
    unchanged = sorted(scanned_names & manifest_names - set(changed))
    return {
        "added": added,
        "changed": changed,
        "deleted": deleted,
        "unchanged": unchanged,
    }


def load_manifest(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != MANIFEST_VERSION:
            return {}
        return data
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_manifest(path: str, payload: dict) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


class IndexManager:
    """增量索引同步器"""

    def __init__(self, vector_manager: VectorStoreManager):
        self.vm = vector_manager
        self.manifest_path = APP_CONFIG.index_manifest_path

    def _build_manifest(self, signature: dict, files: dict) -> dict:
        return {
            "version": MANIFEST_VERSION,
            "signature": signature,
            "updated_at": _now_iso(),
            "files": files,
        }

    def _full_rebuild(self) -> dict:
        logger.info("🔄 全量重建索引")
        loader = DocumentLoader()
        documents = loader.load_and_split_documents()
        if not documents:
            raise RuntimeError("没有可索引的文档")
        self.vm.create_vector_store(documents)

        per_file: dict = {}
        for doc in documents:
            source = doc.metadata.get("source", "")
            per_file.setdefault(source, 0)
            per_file[source] += 1
        manifest_files = {
            name: {"sha256": info["sha256"], "size": info["size"], "chunks": per_file.get(name, 0)}
            for name, info in scan_documents(APP_CONFIG.disease_dir).items()
        }
        write_manifest(
            self.manifest_path,
            self._build_manifest(self.vm._index_signature(), manifest_files),
        )
        logger.info(f"✅ 全量索引完成: {len(documents)} 块 / {len(manifest_files)} 文件")
        return {"mode": "rebuild", "files": len(manifest_files), "chunks": len(documents)}

    def sync(self, force_rebuild: bool = False) -> dict:
        """执行增量同步；索引缺失/指纹变化时自动全量重建"""
        if force_rebuild:
            return self._full_rebuild()

        manifest = load_manifest(self.manifest_path)
        vector_store = self.vm.vector_store

        signature = self.vm._index_signature()
        if vector_store is None or manifest.get("signature") != signature:
            return self._full_rebuild()

        scanned = scan_documents(APP_CONFIG.disease_dir)
        changes = compute_changes(scanned, manifest.get("files", {}))
        if not any(changes[key] for key in ("added", "changed", "deleted")):
            logger.info("✅ 索引已是最新，跳过 embedding")
            return {"mode": "noop", "files": len(scanned), "changes": changes}

        logger.info(
            f"🧩 增量索引: +{len(changes['added'])} ~{len(changes['changed'])} "
            f"-{len(changes['deleted'])}（未变 {len(changes['unchanged'])}）"
        )

        collection = vector_store._collection
        for name in changes["deleted"] + changes["changed"]:
            collection.delete(where={"source": name})

        targets = set(changes["added"] + changes["changed"])
        loader = DocumentLoader()
        raw_docs = loader.load_documents()
        selected = [doc for doc in raw_docs if doc.metadata.get("source") in targets]
        chunks = loader.split_documents(selected)

        if chunks:
            ids = [
                f"{doc.metadata.get('source')}::{doc.metadata.get('chunk_index')}" for doc in chunks
            ]
            vector_store.add_documents(chunks, ids=ids)

        # 重建 BM25（全量分词成本低，保证与 Chroma 同步）
        self.vm._build_bm25_index()

        files = dict(manifest.get("files", {}))
        for name in changes["deleted"]:
            files.pop(name, None)
        for name in changes["changed"] + changes["added"]:
            files[name] = {
                "sha256": scanned[name]["sha256"],
                "size": scanned[name]["size"],
                "chunks": sum(1 for doc in chunks if doc.metadata.get("source") == name),
            }

        write_manifest(self.manifest_path, self._build_manifest(signature, files))
        logger.info(
            f"✅ 增量索引完成: 更新 {len(targets)} 文件，删除 {len(changes['deleted'])} 文件"
        )
        return {
            "mode": "incremental",
            "files": len(files),
            "changes": changes,
            "updated_chunks": len(chunks),
        }
