import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env 环境变量
load_dotenv()

# OpenRouter 基础配置
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL_NAME = "qwen/qwen3.6-plus:free"

def get_llm_client() -> OpenAI:
    """获取 OpenAI 兼容客户端 (配置为了 OpenRouter)"""
    if not OPENROUTER_API_KEY:
        raise ValueError("未检测到 OPENROUTER_API_KEY，请确保在 .env 填入并生效。")
    
    return OpenAI(
        base_url=BASE_URL,
        api_key=OPENROUTER_API_KEY,
    )
