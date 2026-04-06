import argparse
import os
from extractor import chunk_text, extract_graph_from_text
from graph_builder import GraphManager
from community_builder import detect_communities, generate_community_summaries
from search_local import local_search
from search_global import global_search

def build():
    print("====== [启动阶段 1: 全局知识库重构 (Build)] ======")
    sample_path = "data/sample.txt"
    if not os.path.exists(sample_path):
        print(f"目标文件 {sample_path} 没有找到！请随意粘贴一点文本进去。")
        return
        
    with open(sample_path, 'r', encoding='utf-8') as f:
        text = f.read()
        
    # 分块：字数太长会导致抽取失败
    chunks = chunk_text(text, chunk_size=300) 
    manager = GraphManager()
    
    import time
    
    print(f"文件加载完成，切分出 {len(chunks)} 个文本数据块...")
    for i, chunk in enumerate(chunks):
        print(f"\n[大模型提取层] -> 正在读取并抽取第 {i+1} 块内容...")
        extracted = extract_graph_from_text(chunk)
        print(f"[提取成功]: 包含 {len(extracted.get('entities', []))} 个实体，{len(extracted.get('relationships', []))} 对连线。")
        manager.add_data(extracted)
        if i < len(chunks) - 1:
            print("休眠 2 秒以防止触发免费 API 的限流...")
            time.sleep(2)
        
    print("\n[数据库存储层] -> 实体与线索聚合完毕，向 networkx 图结构中写入持久化...")
    manager.save_graph()
    
    print("\n[社区划分层] -> 启动 Leiden 核心算法在网格中寻找紧密相连的高密度社区...")
    communities = detect_communities(manager.graph)
    print(f"算法已将网络自动切割成了 {len(communities)} 个独立的互不相干或弱关联的社区。")
    
    print("\n[宏观认知层] -> 继续派遣大模型深入每个社区研读并总结概要...")
    generate_community_summaries(manager.graph, communities)
    
    print("\n[=== 🚀知识图谱 GraphRAG 数据流水线全部组装处理完毕 ===]")


def query(q: str, mode: str):
    print("====== [交互查询启动系统] ======")
    if mode == "local":
        print(f"[检模式引擎切换]: 🟢 局部探针对齐 (Local Search) \n[目标锁定]: 我们只关心提问中的细枝末节")
        manager = GraphManager()
        manager.load_graph()
        ans = local_search(q, manager)
        print("\n👇 [模型得出的严谨回答]:\n")
        print(ans)
        print("\n" + "="*40)
    elif mode == "global":
        print(f"[检模式引擎切换]: 🔵 俯瞰上帝视角 (Global Search) \n[目标锁定]: 从跨区域的摘要里合并分析出主线特征")
        ans = global_search(q)
        print("\n👇 [模型得出的战略回答]:\n")
        print(ans)
        print("\n" + "="*40)
    else:
        print("指令没听懂。--type 可以传 local 或者 global。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="手工精酿的学习版 GraphRAG (全双核搜索实现)")
    parser.add_argument("action", choices=["build", "query"], help="指派今天这趟列车是用于修建图谱(build) 还是去回答问题(query)")
    parser.add_argument("--type", choices=["local", "global"], default="local", help="查询的维度 (不配的话默认细颗粒度的 local 检索)")
    parser.add_argument("--query", type=str, help="你要去考核系统问的具体问题 (仅 query 模式有效)")
    
    args = parser.parse_args()
    
    if args.action == "build":
        build()
    elif args.action == "query":
        if not args.query:
            print("你忘了写要测试的问题！比如请运行： python main.py query --type global --query '这个故事的主要派系矛盾是什么？'")
        else:
            query(args.query, args.type)
