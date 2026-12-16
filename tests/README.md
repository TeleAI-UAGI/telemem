# TeleMem 测试指南

本目录包含 TeleMem 包的测试文件。

## 测试文件

### 1. `test_basic.py` - 基础功能测试（推荐先运行）

**无需 API key** 的基础功能测试，包括：
- ✅ 模块导入
- ✅ 核心类导入
- ✅ 配置管理
- ✅ Memory 实例化
- ✅ 多模态工具导入
- ✅ mem0 兼容性
- ✅ 包结构验证

**运行方法**：
```bash
# 方法 1：直接运行
python3 tests/test_basic.py

# 方法 2：从当前目录运行
cd tests
python3 test_basic.py

# 方法 3：使用 pytest（如果安装了）
pytest tests/test_basic.py -v
```

**说明**：
`test_basic.py` 覆盖的是包导出、配置、实例化与 mm_utils 导入等接口一致性。若这些测试失败，优先检查 `telemem/__init__.py` 的顶层导出以及默认配置是否与测试预期一致。

---

### 2. `test_telemem.py` - 在线测试（真实 LLM 与向量模型）

**需要 API key，会产生少量费用**（一次完整运行约 25 次 LLM 调用）。默认不会被收集，
只有设置了 `TELEMEM_RUN_API_TESTS` 才会运行。内容包括：
- ✅ `add()` 写入对话中的每一轮
- ✅ 普通 user/assistant 对话（文本中不出现名字）也能写入并检索
- ✅ `search()` 能检索到每条事实，且不会跨 `run_id`
- ✅ `infer=False` 原样写入
- ✅ `add_batch()` 写入各角色与 `events`

每个测试都有断言：API 调用失败、默认模型失效或记忆没有写入时，测试会失败。
每个测试使用独立的临时存储和独立的 `run_id`，不会写入默认存储。

**运行方法**：
```bash
# 使用 TeleMem 的默认配置（OpenAI），与不传配置的 Memory() 和 MCP 服务器相同
export OPENAI_API_KEY="your-api-key-here"
TELEMEM_RUN_API_TESTS=1 pytest tests/test_telemem.py -v

# 使用其他 provider 的配置文件
TELEMEM_RUN_API_TESTS=1 TELEMEM_CONFIG=config/config.ollama.yaml pytest tests/test_telemem.py -v
```

**预期输出**：
```
6 passed
```

### 3. `test_mcp.py` - MCP 服务器测试

**无需 API key** 的 MCP（Model Context Protocol）服务器离线测试，包括：
- ✅ 工具注册表（名称、描述、必填参数）
- ✅ 参数到 TeleMem Memory API 的映射
- ✅ 默认用户作用域与破坏性操作防护
- ✅ 结构化 JSON 错误返回
- ✅ stdout 保护（stdio 传输协议完整性）
- ✅ 基于内存传输的完整客户端/服务器协议往返

**运行方法**：
```bash
pip install "telemem[mcp]"

python3 tests/test_mcp.py

# 或使用 pytest
pytest tests/test_mcp.py -v
```

---

## 快速开始

### 步骤 1：运行基础测试（无需 API key）

```bash
cd /path/to/telemem
python3 tests/test_basic.py
```

如果测试失败，请根据失败项检查包导出、配置或运行环境；该测试不依赖 API key。

### 步骤 2：运行在线测试（需要 API key）

```bash
# 设置 OpenAI API key
export OPENAI_API_KEY="sk-..."

# 运行在线测试
TELEMEM_RUN_API_TESTS=1 pytest tests/test_telemem.py -v
```

---

## 测试覆盖范围

| 测试类别 | test_basic.py | test_telemem.py | 需要 API |
|---------|--------------|-----------------|---------|
| 导入测试 | ✅ | ❌ | ❌ |
| 配置测试 | ✅ | ❌ | ❌ |
| 实例化测试 | ✅ | ❌ | ❌ |
| 包结构测试 | ✅ | ❌ | ❌ |
| mm_utils 测试 | ✅ | ❌ | ❌ |
| 兼容性测试 | ✅ | ❌ | ❌ |
| add 方法测试 | ❌ | ✅ | ✅ |
| search 方法测试 | ❌ | ✅ | ✅ |
| add_batch 方法测试 | ❌ | ✅ | ✅ |
| 默认模型可用性 | ❌ | ✅ | ✅ |

`add()`、`add_batch()`、`search()` 的行为约定另有离线测试 `test_contract.py`，默认模型的配置有离线测试 `test_default_llm.py`。

---

## 常见问题

### Q1: 测试失败 "未设置 OPENAI_API_KEY"

**解决方案**：
```bash
export OPENAI_API_KEY="your-api-key"
```

### Q2: 导入错误 "No module named 'telemem'"

**解决方案**：
```bash
# 确保已安装包
pip install -e .

# 或者添加路径
export PYTHONPATH="/path/to/telemem:$PYTHONPATH"
```

### Q3: API 调用失败 "404 Not Found"

**解决方案**：
检查你的 API endpoint 配置：
```bash
# 使用 OpenAI 官方
export OPENAI_API_KEY="sk-..."

# 或使用自定义 endpoint
export OPENAI_BASE_URL="https://your-endpoint/v1"
```

### Q4: DeprecationWarning "OPENAI_API_BASE is deprecated"

**解决方案**：
使用新的环境变量名：
```bash
# 旧版本（已弃用）
export OPENAI_API_BASE="..."

# 新版本（推荐）
export OPENAI_BASE_URL="..."
```

---

## 测试输出说明

### 成功标志
- `✓` - 测试通过
- `✅` - 全部测试通过
- `🎉` - 庆祝标志

### 失败标志
- `✗` - 测试失败
- `❌` - 测试失败
- `⚠️` - 警告

### 颜色说明
- 🟢 绿色 - 成功
- 🔴 红色 - 失败
- 🔵 蓝色 - 信息
- 🟡 黄色 - 警告

---

## 开发者指南

### 添加新测试

在 `test_telemem.py` 中添加新的测试函数，使用文件里的 `memory`、`run_id`、`errors` 三个 fixture，并用 `assert` 判断结果：
```python
def test_your_feature(memory, run_id, errors):
    """测试你的功能"""
    memory.add(messages=conversation(), user_id=USER, run_id=run_id)

    hits = texts(memory.search("小林住在哪个城市？", user_id=USER, run_id=run_id, limit=3))
    assert any("杭州" in text for text in hits)
    assert errors == []
```

不要用 `return True/False` 表示结果：pytest 不检查返回值，这样的测试永远不会失败。

运行测试：
```bash
TELEMEM_RUN_API_TESTS=1 pytest tests/test_telemem.py -v
```

### 使用 pytest

如果安装了 pytest：
```bash
# 安装 pytest
pip install pytest

# 运行所有测试
pytest tests/ -v

# 运行特定测试
pytest tests/test_basic.py -v

# 运行特定测试函数
TELEMEM_RUN_API_TESTS=1 pytest tests/test_telemem.py::test_add_stores_every_round -v
```

---

## CI/CD 集成

### GitHub Actions 示例

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: |
          pip install -e . pytest
      - name: Run basic tests
        run: |
          python3 tests/test_basic.py
      - name: Run live tests
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          TELEMEM_RUN_API_TESTS: "1"
        run: |
          pytest tests/test_telemem.py -v
```

---

## 性能测试

如需进行性能测试：

```python
import time
from telemem import Memory

memory = Memory()

# 测试 add 性能
start = time.time()
for i in range(100):
    memory.add(f"Test message {i}", user_id="test")
end = time.time()

print(f"添加 100 条记忆耗时: {end - start:.2f} 秒")
```

---

## 报告问题

如果测试失败，请提供：
1. Python 版本：`python3 --version`
2. 包路径：`python3 -c "import telemem; print(telemem.__file__)"`
3. 完整错误信息
4. 操作系统信息

---

**最后更新**: 2026-05-08
**测试状态**: 以本地运行结果为准
