# zvec 浅尝

> 使用 uv 管理项目依赖

## 第三方api相关文档

使用 siliconflow 提供 embedding 模型接口
https://cloud.siliconflow.cn/me/models?types=embedding
https://cloud.siliconflow.cn/me/models?types=rerank
https://docs.siliconflow.cn/cn/api-reference/embeddings/create-embeddings

使用阿里云提供 embedding 模型接口
https://help.aliyun.com/zh/model-studio/embedding#90ac73310c79m

## 目标测试向量数据库和相关文档

测试 zvec 向量数据库效果
以下内容以官方文档为准：

### 官方入口

- GitHub 仓库：https://github.com/alibaba/zvec
- 官网首页：https://zvec.org/en/
- 文档总览（Overview）：https://zvec.org/en/docs
- API 总览（Python / Node.js）：https://zvec.org/en/api-reference/

### 快速开始与建模

- Quickstart：https://zvec.org/en/docs/quickstart/
- Data Modeling（Collection / Doc / Schema）：https://zvec.org/en/docs/concepts/data-modeling/
- Vector Index（Flat / HNSW / IVF）：https://zvec.org/en/docs/concepts/vector-index/
- Inverted Index：https://zvec.org/en/docs/concepts/inverted-index

### 数据操作与查询

- Upsert：https://zvec.org/en/docs/data-operations/upsert
- Conditional Filtering：https://zvec.org/en/docs/data-operations/query/filter

### API 参考（直链）

- Python API： https://zvec.org/api-reference/python/
- Python Collection 类： https://zvec.org/api-reference/collection/
- Node.js API： https://zvec.org/api-reference/nodejs/
- Node.js `ZVecCollection`： https://zvec.org/api-reference/nodejs/classes/ZVecCollection.html
- Node.js `ZVecCollectionSchema`： https://zvec.org/api-reference/nodejs/classes/ZVecCollectionSchema.html

## 本地配置

复制 `.env.example` 到 `.env` 并填写：

- `AI_BASE_URL`：例如 `https://api.siliconflow.cn` 或 `https://api.siliconflow.cn/v1`
- `AI_API_KEY`
- `EMBEDDING_MODEL_NAME`：例如 `Qwen/Qwen3-Embedding-0.6B`

## 运行评测

默认会读取 `datasets/*.json`，逐个语料库创建 zvec collection，插入 docs，并用 queries 做向量检索命中测试：

```bash
uv run python main.py
```

可选参数：

```bash
uv run python main.py --config-dir datasets --pattern "*.json" --default-topk 3 --batch-size 32
```

## 语料配置格式（JSON）

在 `datasets/` 下新增一个 `*.json` 文件即可扩展语料库：

```json
{
  "name": "demo_corpus",
  "description": "可选描述",
  "docs": [
    {
      "id": "doc_001",
      "lang": "zh",
      "text": "文档内容"
    }
  ],
  "queries": [
    {
      "id": "q_001",
      "direction": "en->zh",
      "text": "Query 文本",
      "expected_doc_ids": ["doc_001"],
      "topk": 3
    }
  ]
}
```

字段说明：

- `docs[].id`：文档唯一 ID（同一文件内不能重复）
- `docs[].lang`：语言标签（例如 `zh`、`en`）
- `docs[].text`：用于 embedding 的文档文本
- `queries[].text`：检索 query
- `queries[].expected_doc_ids`：期望命中的文档 ID 列表（命中任一即 PASS）
- `queries[].topk`：该 query 的 top-k（可省略，默认使用 `--default-topk`）
