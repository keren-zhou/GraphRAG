import json
from typing import List
from config import get_llm_client, MODEL_NAME

def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """简单按字数将长文本分块，避免大模型记忆混乱或超出 token 上限"""
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def extract_graph_from_text(text: str) -> dict:
    """调用大模型从单文本块抽取实体和关系"""
    client = get_llm_client()
    
    system_prompt = (
        "你是一个专门提取知识图谱实体与关系的专家。"
        "请从给出的文本中提取出最核心的重要实体，以及这些实体之间的交互或联系。"
        "输出必须为纯 JSON 格式，严格符合以下结构："
        "{"
        "  \"entities\": [\"实体1\", \"实体2\"],"
        "  \"relationships\": ["
        "     {\"source\": \"实体1名称\", \"target\": \"实体2名称\", \"relation\": \"他们俩的具体关系描述\"}"
        "  ]"
        "}"
    )
    
    # 向模型发送请求
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"提取以下文本:\n{text}\n\n注意：只返回 JSON 数据本身，不要包含 Markdown 标记 (如 ```json) 或其他废话。"}
            ],
            temperature=0.1  # 较低温度保证抽取的稳定性
        )
        
        # 处理模型可能产生的 markdown 包裹
        content = response.choices[0].message.content.strip()
        if content.startswith("```json"):
            content = content[7:-3].strip()
        elif content.startswith("```"):
            content = content[3:-3].strip()
            
        data = json.loads(content)
        return data
        
    except Exception as e:
        print(f"解析文本的知识图谱数据时出错: {e}")
        return {"entities": [], "relationships": []}
