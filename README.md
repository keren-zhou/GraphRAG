# GraphRAG：基于知识图谱的检索增强生成（从零实现）

本项目是一个从零手写的 GraphRAG 学习实现。它不依赖微软官方的 `graphrag` 库或其他黑盒框架，所有核心模块均使用 Python 基础库和少量第三方包独立构建，旨在通过阅读和运行代码，**真正理解 GraphRAG 每一个环节在做什么、为什么这样做**。

## 一、什么是 GraphRAG？为什么需要它？

### 1.1 传统 RAG 的局限

传统的 RAG（Retrieval-Augmented Generation）流程是：把文档切块 → 用 Embedding 向量化 → 存入向量数据库 → 用户提问时做相似度检索 → 取出 Top-K 片段 → 交给大模型回答。

这套流程在处理**局部细节问题**时效果很好（例如"第三章提到了什么配方？"），但面对**需要跨文档综合推理的宏观问题**时就力不从心了：

- "整本书的核心矛盾是什么？"
- "哪几个派系之间存在冲突？"
- "所有角色之间的权力关系网络是怎样的？"

这类问题的答案散落在文档的各个角落，不存在某一个片段能直接回答它们。简单的向量相似度匹配无法捕捉到实体之间复杂的连接关系。

### 1.2 GraphRAG 的核心思路

微软在 2024 年发表的论文 *"From Local to Global: A Graph RAG Approach to Query-Focused Summarization"* 提出了 GraphRAG。其核心思路是：

> **在索引阶段就把文档转化为一张知识图谱，利用图的拓扑结构（而非单纯的向量距离）来组织和检索知识。**

具体来说，它在传统 RAG 的基础上引入了两个关键创新：

1. **用 LLM 从文本中提取实体和关系**，构建一张结构化的知识图谱（Knowledge Graph）。
2. **用社区检测算法（Leiden Algorithm）对图进行聚类**，然后为每个社区生成摘要。这些摘要成为回答宏观问题的"预制索引"。

由此产生了两条互补的检索路径：
- **Local Search（局部检索）**：从问题中的实体出发，沿着图的边找到相关的邻居节点和关系，精确回答微观问题。
- **Global Search（全局检索）**：利用预先生成的社区摘要，综合多个社区的信息，回答跨越整个数据集的宏观问题。

## 二、本项目的技术架构与实现

### 2.1 完整流水线一览

```mermaid
flowchart TD
    subgraph Build Phase [BUILD 阶段：离线索引]
        direction TB
        text["原始文本"] --> chunk["文本分块"]
        chunk --> extract["LLM 实体/关系抽取"]
        extract --> build_graph["NetworkX 建图 ─→ 保存"]
        build_graph --> leiden["Leiden 社区检测"]
        leiden --> summary["LLM 生成社区摘要 ─→ 保存"]
    end

    subgraph Query Phase [QUERY 阶段：在线检索]
        direction TB
        question["用户提问"] --> extract_query["LLM 提取查询实体"]
        
        extract_query --> local_search["Local Search<br>(匹配节点邻居)"]
        extract_query --> global_search["Global Search<br>(读取社区摘要)"]
        
        local_search --> local_ctx["图谱上下文"]
        global_search --> global_ctx["摘要上下文"]
        
        local_ctx --> final_answer["LLM 生成最终回答"]
        global_ctx --> final_answer
    end

    summary -.->|提供数据基础| global_search
    build_graph -.->|提供数据基础| local_search
```

### 2.2 各模块技术详解

#### Step 1：文本分块与实体/关系抽取 — `extractor.py`

| 技术点 | 说明 |
|--------|------|
| 分块策略 | 按固定字符数（默认 300 字）滑动切割，确保每块不超出 LLM 上下文窗口 |
| 抽取方式 | 通过精心设计的 System Prompt，强制 LLM 输出 JSON 格式的 `{entities, relationships}` 结构 |
| 输出解析 | 兼容模型可能输出的 Markdown 代码块包裹（` ```json ... ``` `），自动剥离后用 `json.loads` 解析 |
| 温度参数 | 设为 `0.1`（极低随机性），保证抽取结果的稳定性和一致性 |

**原理**：LLM 本身已经具备了强大的语义理解能力，我们通过结构化的 Prompt 指令，将它变成一个"信息抽取引擎"。每个文本块被独立处理，产出的实体和关系会在下一步被合并到统一的图中。

#### Step 2：图谱构建与持久化 — `graph_builder.py`

| 技术点 | 说明 |
|--------|------|
| 图类型 | `networkx.Graph`（无向图），适合表示对称的关联关系 |
| 节点 | 每个实体名称作为一个节点 |
| 边 | 每对关系作为一条边，边属性包含 `relation`（关系描述）和 `weight`（出现次数） |
| 去重合并 | 如果同一对实体在多个文本块中被重复提取，关系描述会拼接，权重会累加 |
| 持久化 | 使用 `nx.node_link_data()` 序列化为 JSON 格式保存到 `data/graph.json` |

**原理**：NetworkX 是 Python 最成熟的图分析库，它将所有节点和边维护在内存中。对于学习项目而言，这比部署 Neo4j 等外部图数据库简单得多，且完全够用。核心的去重合并逻辑保证了跨文本块的实体能被正确统一。

#### Step 3：Leiden 社区检测与摘要生成 — `community_builder.py`

**这是 GraphRAG 区别于普通图检索的核心创新。**

| 技术点 | 说明 |
|--------|------|
| 算法 | Leiden 算法（Louvain 的改进版），通过优化模块度（Modularity）来划分社区 |
| 库 | `igraph` + `leidenalg`（微软官方使用 `graspologic`，底层原理一样） |
| 格式转换 | NetworkX 图 → igraph 图（因为 `leidenalg` 只接受 igraph 格式） |
| 社区摘要 | 对每个社区提取内部子图，将节点列表和边关系拼接成文本，交给 LLM 生成 50-150 字的概括性摘要 |
| 输出 | 包含各社区节点列表和 LLM 摘要的 JSON 文件 `data/community_summaries.json` |

**原理**：Leiden 算法的目标是找到图中"内部连接紧密、对外连接稀疏"的节点群组。比如在《西游记》中，"花果山-石猴-群猴-水帘洞"自然会聚成一个社区，而"天庭-玉帝-太白金星-弼马温"会聚成另一个。这种自动聚类让我们能在不人工标注的情况下发现数据中的主题结构。为每个社区生成的摘要就是 Global Search 的数据基础——回答宏观问题时，LLM 不需要遍历所有节点，只需要阅读这些预先准备好的摘要即可。

#### Step 4a：Local Search（局部检索） — `search_local.py`

```
用户问题 → LLM 提取问题中的实体名 → 在 NetworkX 中匹配节点
                                          → 获取 1 阶邻居及边关系
                                          → 序列化为文本上下文
                                          → LLM 基于上下文生成回答
```

**适用场景**：针对特定实体的细节型问题，如"孙悟空的兵器叫什么？""东海龙王是谁？"

**原理**：这是**最直观的图检索**。我们先用 LLM 从问题中解析出关键实体，然后在知识图谱上以这些实体为圆心、以 1 阶邻居为半径画圆，把圆内所有的关系信息提取出来作为精确的上下文。这比向量检索更精确，因为它利用的是**显式的结构化关系**而非模糊的语义距离。

#### Step 4b：Global Search（全局检索） — `search_global.py`

```
用户问题 → 读取所有社区摘要 → 拼接为统一上下文 → LLM 综合分析生成回答
```

**适用场景**：跨主题的宏观分析型问题，如"故事中有哪些势力在对抗？""主角是如何一步步崛起的？"

**原理**：社区摘要是在 Build 阶段就由 LLM 预先生成的"浓缩精华"。当用户提出宏观问题时，我们不再需要逐个遍历图的每个节点，而是直接将这些摘要汇总交给 LLM 做综合分析。在本项目的简化实现中，所有摘要被一次性拼合；在微软的工业级实现中，这一步会采用 Map-Reduce 模式：先让 LLM 为每个摘要打相关性分数，筛选出高分摘要，再统一生成回答。

### 2.3 技术栈总结

| 组件 | 技术选型 | 对应微软官方 |
|------|---------|-------------|
| 大模型调用 | OpenAI SDK（连接 OpenRouter） | Azure OpenAI |
| 模型 | `qwen/qwen3.6-plus:free` | GPT-4 |
| 图数据结构 | NetworkX（内存图） | Pandas DataFrame + LanceDB |
| 社区检测 | igraph + leidenalg | graspologic |
| 持久化 | JSON 文件 | Parquet 文件 |
| 命令行 | argparse | GraphRAG CLI |

## 三、快速开始

### 3.1 安装依赖

```bash
pip install -r requirements.txt
```

### 3.2 配置 API Key

编辑项目根目录下的 `.env` 文件，填入你的 OpenRouter API Key：
```
OPENROUTER_API_KEY="sk-or-v1-你的密钥"
```

### 3.3 构建知识图谱（Build）

将你要分析的文本放入 `data/sample.txt`（默认已包含《西游记》前几回节选），然后运行：

```bash
python main.py build
```

该命令会依次执行：文本分块 → LLM 实体抽取（含 2 秒防限流间隔）→ NetworkX 建图 → Leiden 社区划分 → LLM 社区摘要生成。完成后在 `data/` 目录下生成 `graph.json` 和 `community_summaries.json`。

### 3.4 查询问答（Query）

**局部检索**（适合细节问题）：
```bash
python main.py query --type local --query "孙悟空的兵器是什么？东海龙王叫什么名字？"
```

**全局检索**（适合宏观问题）：
```bash
python main.py query --type global --query "从整体来看，这个故事中存在哪些势力冲突？石猴为什么敢反复挑战权威？"
```

## 四、项目结构

```
GraphRAG/
├── config.py              # API 配置与 LLM 客户端初始化
├── extractor.py           # 文本分块 + LLM 实体/关系抽取
├── graph_builder.py       # NetworkX 图构建、存储与邻居查询
├── community_builder.py   # Leiden 社区检测 + LLM 社区摘要生成
├── search_local.py        # Local Search：基于图拓扑的局部检索
├── search_global.py       # Global Search：基于社区摘要的全局检索
├── main.py                # CLI 入口（build / query）
├── data/
│   └── sample.txt         # 测试文本（西游记节选）
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板
└── .gitignore
```

## 五、参考文献

- **GraphRAG 论文**：[From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) (Microsoft Research, 2024)
- **Leiden 算法论文**：[From Louvain to Leiden: guaranteeing well-connected communities](https://www.nature.com/articles/s41598-019-41695-z) (Traag et al., 2019)
- **微软官方实现**：[microsoft/graphrag](https://github.com/microsoft/graphrag)
