import networkx as nx
import json
import os

class GraphManager:
    def __init__(self, save_path="data/graph.json"):
        # 我们使用无向图来简化双向关系复杂度，如果是严格的上下级可以换 nx.DiGraph
        self.graph = nx.Graph() 
        self.save_path = save_path

    def add_data(self, extraction_data: dict):
        """将提取出来的数据录入到 networkx 图中"""
        
        # 1. 录入节点
        for entity in extraction_data.get("entities", []):
            if not self.graph.has_node(entity):
                self.graph.add_node(entity)

        # 2. 录入相关的边（关系）
        for rel in extraction_data.get("relationships", []):
            source = rel.get("source")
            target = rel.get("target")
            relation = rel.get("relation")

            # 有时抽取的 source/target 并未包含在 entities 数组中，作为冗余保护我们再添加一次
            if not self.graph.has_node(source):
                self.graph.add_node(source)
            if not self.graph.has_node(target):
                self.graph.add_node(target)

            # 更新权重与多重关系的字符串拼接
            if self.graph.has_edge(source, target):
                existing_rel = self.graph[source][target].get('relation', '')
                if relation not in existing_rel:
                    self.graph[source][target]['relation'] = existing_rel + f",并且{relation}"
                self.graph[source][target]['weight'] = self.graph[source][target].get('weight', 1) + 1
            else:
                self.graph.add_edge(source, target, relation=relation, weight=1)

    def save_graph(self):
        """序列化图到本地 json 中保存"""
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        data = nx.node_link_data(self.graph)
        with open(self.save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"图数据已保存至 {self.save_path}")

    def load_graph(self):
        """从本地 json 恢复生成 networkx 图对象"""
        if os.path.exists(self.save_path):
            with open(self.save_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.graph = nx.node_link_graph(data)
        else:
            print(f"警告：未找到本地图数据 {self.save_path}，当前图为空。")
            
    def get_neighbors(self, entity: str) -> list:
        """获取指定实体的 1 阶邻居 (直接相邻的节点)"""
        if not self.graph.has_node(entity):
            return []
        return list(self.graph.neighbors(entity))
