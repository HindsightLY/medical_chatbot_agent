"""
工具模块
包含外部API集成和业务相关工具
"""

from src.tools.medical_tools import chat_general, get_weather, search_medical_knowledge, tools
from src.tools.news_tool import NewsRequest, NewsResponse, get_daily_news

# 导出常用工具
__all__ = [
    "get_daily_news",
    "NewsResponse",
    "NewsRequest",
    "search_medical_knowledge",
    "get_weather",
    "chat_general",
    "tools",
]
