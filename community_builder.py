import networkx as nx
import igraph as ig
import leidenalg
import json
import os
import time
from config import get_llm_client, MODEL_NAME

def detect_communities(nx_graph: nx.Graph) -> dict:
    """
    使用 Leiden 算法发现图谱中的社区聚类现象
    返回值：字典映射 {社区ID (int): [包含的节点1, 节点2...]}
    """
    if len(nx_graph.nodes()) == 0:
        return {}

    # 将 networkx 转换为 igraph (这是 leidenalg 需要的格式)
    nodes = list(nx_graph.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    edges = [(node_to_idx[u], node_to_idx[v]) for u, v in nx_graph.edges()]
    
    # 建立 igraph 对象
    g = ig.Graph(edges=edges, directed=False)
    
    # 运行 Leiden 算法寻找图分割
    partition = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition)
    
    communities = {}
    for node_idx, comm_id in enumerate(partition.membership):
        node_name = nodes[node_idx]
        
        # 可选：我们可以把社区类别打回 networkx 节点上，以备后续用
        nx_graph.nodes[node_name]['community'] = comm_id
        
        if comm_id not in communities:
            communities[comm_id] = []
        communities[comm_id].append(node_name)
        
    return communities


def generate_community_summaries(nx_graph: nx.Graph, communities: dict, save_path="data/community_summaries.json"):
    """
    为刚刚用 Leiden 算法分出来到的每一个社区，请求 LLM 生成一段该社区的故事摘要
    这里就是实现 Global Search (宏观视角) 的关键基石。
    """
    client = get_llm_client()
    summaries = {}
    
    for comm_id, nodes in communities.items():
        print(f" -> 正在为社区 {comm_id} (含 {len(nodes)} 个节点) 生成宏观摘要...")
        
        # 截取该社区的所有内部关系
        subgraph = nx_graph.subgraph(nodes)
        edges_desc = []
        for u, v, data in subgraph.edges(data=True):
            edges_desc.append(f" - {u} 和 {v} 的关系这是: {data.get('relation', '')}")
            
        context_str = f"本组核心实体及概念包括：{', '.join(nodes)}\n\n核心关联如下：\n" + "\n".join(edges_desc)
        
        system_prompt = (
            "你是一位出色的数据分析员。请根据我提供的群组实体和它们内部的关联网，总结这个群体的核心主题、突发事件和整体性质。"
            "用清晰明了的一小段话(50-150字)做出报告摘要。"
        )
        
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"需要分析的数据如下：\n{context_str}"}
                ],
                temperature=0.3
            )
            
            summary = response.choices[0].message.content.strip()
            summaries[comm_id] = {
                "nodes": nodes,
                "summary": summary
            }
        except Exception as e:
            print(f"处理社区 {comm_id} 时出现错误: {e}")
            summaries[comm_id] = {"nodes": nodes, "summary": "生成摘要失败。"}
        
        print("休眠 2 秒以防止触发免费 API 的限流...")
        time.sleep(2)

    # 保存结果
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(f"本批次的社区摘要生成完毕并已被保存至 {save_path}")
    
    return summaries
