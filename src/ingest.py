"""
索引构建 / 增量同步命令

用法:
  python -m src.ingest              # 差分同步（索引不存在则全量）
  python -m src.ingest --rebuild    # 强制全量重建
"""

import argparse
import json

from config.app_config import APP_CONFIG
from src.service.index_manager import IndexManager
from src.service.vector_store import VectorStoreManager
from src.utils.logger_config import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="构建/更新医学知识库索引")
    parser.add_argument("--rebuild", action="store_true", help="强制全量重建")
    args = parser.parse_args()

    APP_CONFIG.ensure_data_dirs()
    manager = VectorStoreManager()
    stats = IndexManager(manager).sync(force_rebuild=args.rebuild)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    logger.info(f"✅ 索引任务完成: {stats['mode']}")


if __name__ == "__main__":
    main()
