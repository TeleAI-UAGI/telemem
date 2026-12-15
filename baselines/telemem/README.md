## 使用

```bash
# 配置修改见config.yaml
# 结果保存在result/result.json
python eval.py

# 计算分数
python eval_score.py
```

## 用安装包评测（eval_package.py）

`eval.py` 运行的是研究版流程（`telemem_legacy.py`）。`eval_package.py` 用已安装的 `telemem` 包跑同一个评测：
用 `add_batch()` 写入、`search()` 检索；对话转消息的方式、轮次切分、回答提示词、回答模型和计分方式都与 `eval.py` 相同，
因此两者的差别只在记忆系统本身。

```bash
python eval_package.py            # 全部 28 段对话
python eval_package.py --limit 2  # 先用前两段对话快速检查
python eval_package.py --workers 4  # 同时处理 4 段对话
```

每个问题默认检索 15 条记忆（`--top-k`）：技术报告中从三个记忆库各取前 5 条，而 `search()` 把三个范围合并排序，15 条是相同的总量。

结果保存在 `runs/package/`：`result.json` 的格式与 `result/result.json` 相同；`run.json` 记录包版本、每段对话的轮数与写入的记忆数、
写入时的报错数（`ingest_errors_n` 应为 0）以及准确率。每段对话使用独立的记忆库。中断后可直接重跑：已完成的对话会跳过，未完成的对话会清空后重新写入；`--redo-errors` 会重新写入出现过报错的对话。

使用托管的 OpenAI 兼容接口时，在配置中把 LLM 和 embedder 的 `api_key` 写成 `${OPENAI_API_KEY}`，并加上
`--answer-base-url ... --answer-model ... --answer-api-key-env OPENAI_API_KEY --answer-extra-body '{}'`。

对比两个版本时，在两个环境中各跑一次并指定不同的 `--workdir`，例如一个环境 `pip install telemem==1.10.2`，
另一个环境安装当前代码（在仓库根目录 `uv sync`）。脚本只调用 `add_batch()` 和 `search()`。
