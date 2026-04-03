import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class Config:
    """全局配置类：集中管理 API 密钥、模型参数、持久化路径等配置"""
    
    # === API 配置 ===
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")  # 通义千问 API 密钥
    DEFAULT_MODEL = os.getenv("DASHSCOPE_MODEL")  # 默认使用的模型名称
    TEMPERATURE = 0.8  # LLM 温度参数，控制生成结果的随机性

    # === 持久化路径配置 ===
    VECTOR_STORE_PATH = "./storage/indexes"  # 向量索引存储路径
    MEMORY_PERSIST_PATH = "./storage/memories"  # 对话记忆存储路径
    EMOTION_PERSIST_PATH = "./storage/emotions"  # 情绪状态存储路径

    # === 内存管理配置 ===
    MEMORY_TOKEN_LIMIT = 8000  # 记忆的最大 token 数限制
