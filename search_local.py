from config import get_llm_client, MODEL_NAME
from graph_builder import GraphManager

def extract_query_entities_from_text(query: str) -> list:
    """第一步：用大模型从用户的问题中提取他想查询的实体词"""
    client = get_llm_client()
    system_prompt = "请提取出用户问题中的核心实体（人物、地点、事物等），仅返回逗号分隔的名字，如果提问太宽泛没有具体实体请返回空。"
    
    try:
        res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1
        )
        entities_str = res.choices[0].message.content.strip()
        if not entities_str or entities_str.lower() in ['none', '空']:
            return []
        # 分割并去除前后空格
        return [e.strip() for e in entities_str.split(",") if e.strip()]
    except Exception as e:
        print(f"提取查询实体失败: {e}")
        return []

def local_search(query: str, graph_manager: GraphManager):
    """
    运行局部的图谱查询：
    步骤：提问中抽实体 -> 在网络图中配对找邻居与连线 -> 拼接作为前置知识 -> LLM生成结果
    """
    entities = extract_query_entities_from_text(query)
    print(f" -> 问题中成功分析出的关键实体为: {entities}")
    
    context_lines = []
    
    # 抽取图谱中的邻接结构
    for entity in entities:
        if graph_manager.graph.has_node(entity):
            # 获取一阶邻居
            neighbors = graph_manager.get_neighbors(entity)
            for n in neighbors:
                rel = graph_manager.graph[entity][n].get('relation', '')
                context_lines.append(f"{entity} 经过图谱发现关系 [{rel}] 指向 {n}")
                
    if not context_lines:
        return "抱歉，在知识图谱数据库中，没有找到与您问题实体直接相关的详细微观条目。"
        
    # 去除重复上下文并进行字符串排版
    context_str = "\n".join(list(set(context_lines)))
    print(" -> 注入供大模型参考的精确局部子图文本:\n" + context_str)
    
    # QA 生成环节
    client = get_llm_client()
    system_prompt = "你是一个精确的问答人工智能。请仅根据提供的知识图谱上下文文本来回答用户的问题。如果上下文里没有，请如实告知不知道，不要凭空瞎猜。"
    
    res = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"被提供的图谱上下文信息：\n{context_str}\n\n我的问题是：{query}"}
        ],
        temperature=0.4
    )
    
    return res.choices[0].message.content.strip()
