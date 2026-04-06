import json
import os
from config import get_llm_client, MODEL_NAME

def load_community_summaries(filepath="data/community_summaries.json"):
    if not os.path.exists(filepath):
        return {}
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def global_search(query: str, summaries_path="data/community_summaries.json"):
    """
    运行基于全景的问答检索 (Global Search)。
    核心逻辑不在于节点到节点的链路（Edge），而是将建图时产生的每一块“社区摘要（Community Summary）”揉碎。
    这用来回答类似：“这篇合集总体讲了什么？”、“文中最大的反派和派系是谁？”这种宏观感受题。
    
    注意：为简化实现供学习，这是把所有摘录做了一次性串联。在真实极大规模应用中，需要通过 Map-Reduce
    让大模型并行给每一批摘要打分筛选，再统一回答。
    """
    summaries = load_community_summaries(summaries_path)
    if not summaries:
        return "本地未找到社区摘要数据，请先先确保执行了 build 构建图谱阶段。"
        
    combined_context = []
    for comm_id, data in summaries.items():
        summary_text = data.get("summary", "")
        # 将我们提前算好的所有小团体的“结案陈词”合并
        combined_context.append(f"[群组 {comm_id} 独立摘要报告]：{summary_text}")
        
    context_str = "\n".join(combined_context)
    
    print(f" -> 读取到的全局社区概括上下文长度约完毕: {len(context_str)} 字")
    
    client = get_llm_client()
    system_prompt = (
        "你是拥有宏伟战略视角的数据统筹分析助手。"
        "系统刚刚为你提交了由底层分析员划分好的各个'局部社区摘要'。"
        "请参考并综合整理下述所有的社区摘要，回答用户关于该数据集的整体性或者跨越不同人群的宏观问题。"
    )
    
    try:
        res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"全部社区宏观报告拼合：\n{context_str}\n\n针对上述所有的脉络，我的问题是：{query}"}
            ],
            temperature=0.5
        )
        
        return res.choices[0].message.content.strip()
    except Exception as e:
        return f"宏观视角解析失败: {e}"
