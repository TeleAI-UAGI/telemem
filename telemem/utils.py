import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from telemem.configs import TeleMemoryConfig


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_environment(value: Any, config_path: Path) -> Any:
    """Expand ``${NAME}`` references in parsed config values.

    Expansion happens after parsing, so an environment value cannot inject YAML
    keys or change the type/structure of the configuration document.
    """
    if isinstance(value, dict):
        return {key: _expand_environment(item, config_path) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item, config_path) for item in value]
    if not isinstance(value, str):
        return value

    missing = set()

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.getenv(name)
        if not resolved:
            missing.add(name)
            return match.group(0)
        return resolved

    expanded = _ENV_REFERENCE.sub(replace, value)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(
            f"Environment variable(s) referenced by {config_path} are not set: {names}"
        )
    return expanded


def load_config(config_path: str) -> TeleMemoryConfig:
    """Load a TeleMem YAML/JSON config and resolve its environment references.

    The file extension selects the format, whatever its case. A YAML file that
    is empty or holds only comments gives the default configuration.
    """
    config_path = Path(config_path)
    suffix = config_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:  # an empty file, or one with only comments
            data = {}
    elif suffix == ".json":
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raise ValueError("Unsupported config file format. Use .yaml, .yml or .json")
    if not isinstance(data, dict):
        raise ValueError(
            f"{config_path} must hold a mapping of settings at its top level; "
            f"found {type(data).__name__}"
        )
    return TeleMemoryConfig(**_expand_environment(data, config_path))


def parse_messages(messages):
    response = ""
    for msg in messages:
        if msg["role"] == "system":
            response += f"system: {msg['content']}\n"
        if msg["role"] == "user":
            response += f"user: {msg['content']}\n"
        if msg["role"] == "assistant":
            response += f"assistant: {msg['content']}\n"
    return response

def get_recent_messages_prompt(parsed_messages, context_messages):
    system_prompt = "你是一个有帮助的助手。"
    user_prompt = f'''
在对话区中我会给你一轮对话以及这轮对话之前的若干轮对话，请你用20-100个字总结这轮对话的摘要。
你的总结要精简一些，能表达清楚意思即可。同时要尽可能覆盖对话中的关键名词、时间、动作等要点。并按照格式区的格式输出。
需要你总结的对话{{
{parsed_messages}
}}
该轮对话之前的若干轮对话{{
{context_messages}
}}
格式区{{
这段内容的摘要是：
[具体摘要内容]
例如{{
这段内容的摘要是：
[小红喜欢吃红富士苹果。小兰不喜欢吃苹果，她更喜欢吃菠萝。他们说果唯伊水果店的水果最好。]
}}
}}
'''.strip()
    return system_prompt, user_prompt

def mentions_speaker(messages, name):
    """Whether `name` appears in the dialogue as the summary prompt shows it:
    in a message, or as the role label of a line ("user", "assistant", "system")."""
    return str(name).casefold() in parse_messages(messages).casefold()


def get_person_prompt(parsed_messages, context_messages, target_character, target_is_user=False):
    """The prompt that summarises a round for one character's profile.

    `target_is_user` adds a note that the character is the `user` speaker. It is
    for a dialogue that never names the character, where the model could not
    otherwise tell which speaker the profile belongs to.
    """
    system_prompt = "你是一个有帮助的助手。"
    speaker_note = (
        f"\n说明：对话中没有出现“{target_character}”这个名字。“{target_character}”就是对话中的 user，"
        "即以“user:”开头发言的一方；以“assistant:”开头的是与其对话的另一方。\n"
        if target_is_user else ""
    )
    user_prompt = f'''
在对话区中，我会提供一轮新的对话以及这轮对话之前的若干轮上下文。
你的任务是：**聚焦于“{target_character}”这个角色**，从这轮对话中抽取以下四类关键信息：

1.  **人物关系与互动**：他/她与其他角色的关系、情感或具体行为（如：对谁做了什么？谁对他/她怎样？）。
2.  **情节发展与事件细节**：他/她参与或涉及的具体事件、任务、决定或结果。
3.  **角色特征与背景**：他/她的性格特点、个人偏好、能力、习惯或身份背景。
4.  **具体物品与地点**：他/她拥有、使用或出现的特定物品、礼物，以及他/她所在的地点。

请将抽取出的信息，用一个简洁的中文句子总结出来，确保覆盖关键名词、动作和要点。然后，按照“格式区”指定的格式输出。

需要你分析的本轮对话{{
{parsed_messages}
}}

该轮对话之前的若干轮上下文{{
{context_messages}
}}

目标角色：{target_character}
{speaker_note}
格式区{{
这段内容的摘要是：
[具体摘要内容]
例如{{
这段内容的摘要是：
[肃火向萧炎坦白自己命不久矣，并希望他能离开以保全自己。]
}}
}}
'''.strip()
    return system_prompt, user_prompt

def get_update_memory_prompt(new_mem_text, similar_mem_text):
    system_prompt = "你是一个专业的记忆整理助手，负责对记忆进行增删操作。"
    user_prompt = f'''
你将收到一组**已有记忆**和一条或几条**新记忆**。请根据以下规则进行处理：
- 新记忆不用做任何改动
- 如果新记忆包含已有记忆中没有的新信息，应保留
- 如果新记忆是重复或无价值的，则去除

请输出保留后的记忆列表，格式为JSON：
{{
  "stored_memories": [
    {{"summary": "保留后的记忆摘要1"}},
    {{"summary": "保留后的记忆摘要2"}}
  ]
}}

相似记忆片段：
{similar_mem_text}

新记忆片段：
{new_mem_text}
'''.strip()

    return system_prompt, user_prompt


def parse_stored_summaries(response: str) -> List[str]:
    """The summaries that a reply to `get_update_memory_prompt` says to keep.

    Blank summaries are dropped, and a reply with no `stored_memories` keeps
    nothing. Any other departure from the requested format raises, so that the
    caller treats the reply as a failed merge instead of storing part of it.
    """
    result = json.loads(response)
    summaries = [item["summary"] for item in result.get("stored_memories", [])]
    for summary in summaries:
        if not isinstance(summary, str):
            raise ValueError(f"a stored memory's summary must be text, not {type(summary).__name__}")
    return [summary for summary in summaries if summary.strip()]


def extract_events_from_text(text: str) -> List[str]:
    """
    适配 BASE_PROMPT 的摘要格式：
    这段内容的摘要是：
    [具体摘要内容]
    支持括号/中文括号，支持摘要出现在同一行或下一行。
    若未匹配到该格式，则回退到 JSON / 条目 / 触发词分句等抽取逻辑。
    """
    def strip_code_fences(s: str) -> str:
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s.strip())
        s = re.sub(r"\s*```$", "", s.strip())
        s = re.sub(r"^~~~[a-zA-Z0-9_-]*\s*", "", s.strip())
        s = re.sub(r"\s*~~~$", "", s.strip())
        return s

    def cleanup_tail_punct(s: str) -> str:
        return s.strip().strip("；;，,。.\u3000 ")

    def try_parse_json(s: str) -> List[str]:
        m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.S)
        if not m:
            return []
        json_chunk = m.group(1)
        try:
            obj = json.loads(json_chunk)
        except Exception:
            try:
                fixed = json_chunk.replace("'", "\"")
                obj = json.loads(fixed)
            except Exception:
                return []
        out = []
        def pick_text_from_obj(o):
            for k in ["event", "text", "content", "summary", "事件", "句子"]:
                if isinstance(o, dict) and k in o and isinstance(o[k], str):
                    return o[k]
            if isinstance(o, str):
                return o
            return None
        if isinstance(obj, list):
            for it in obj:
                s_it = pick_text_from_obj(it)
                if s_it:
                    out.append(cleanup_tail_punct(s_it))
        elif isinstance(obj, dict):
            for key in ["events", "data", "结果", "items", "列表"]:
                if key in obj and isinstance(obj[key], list):
                    for it in obj[key]:
                        s_it = pick_text_from_obj(it)
                        if s_it:
                            out.append(cleanup_tail_punct(s_it))
            s_self = pick_text_from_obj(obj)
            if s_self:
                out.append(cleanup_tail_punct(s_self))
        return [x for x in out if x]

    def split_semicolon_blocks(s: str) -> List[str]:
        parts = re.split(r"[；;\n]", s)
        trigger_words = [
            "因为", "由于", "因此", "于是", "从而", "导致", "以致", "结果", "之后", "后来", "随后", "再度", "再次",
            "提出", "通知", "联系", "同意", "拒绝", "劝", "劝阻", "答应", "承诺", "安慰", "帮助", "报警", "求助",
            "指责", "控诉", "道歉", "解释", "认为", "确认", "自述", "决定", "申请", "取消", "延期", "复合", "分手",
            "离婚", "辞职", "解雇", "退还", "拒付", "送医", "住院", "签署", "签约", "转告", "转达", "汇报", "反馈"
        ]
        out = []
        for p in parts:
            t = cleanup_tail_punct(p)
            if len(t) >= 4 and any(w in t for w in trigger_words):
                out.append(t)
        return out

    def strip_bullet_prefix(line: str):
        patterns = [
            r"^\s*\(?\d{1,3}[)\.、:：]\s*",
            r"^\s*[（(]\d{1,3}[）)]\s*",
            r"^\s*[①-⑳]\s*",
            r"^\s*[一二三四五六七八九十百千][、.：:]\s*",
            r"^\s*事件(?:\d+|[一二三四五六七八九十百千]+)\s*[：:]\s*",
            r"^\s*[-–—•·\*]\s*",
        ]
        for pat in patterns:
            m = re.match(pat, line)
            if m:
                rest = line[m.end():].strip()
                return True, rest
        return False, line.strip()

    def remove_example_blocks(s: str) -> str:
        return re.sub(r"例如\s*[\{【［\[][\s\S]*?[\}】］\]]", "", s)

    def parse_summary_format(s: str) -> List[str]:
        s = remove_example_blocks(s)
        marker_pat = re.compile(r"这段内容的摘要是\s*[：:]\s*", flags=re.S)
        candidates = []

        for m in marker_pat.finditer(s):
            tail = s[m.end():]
            br_pat = re.compile(r"[\[\【\［]\s*(.+?)\s*[\]\】\］]", flags=re.S)
            br_m = br_pat.search(tail)
            if br_m:
                cand = cleanup_tail_punct(br_m.group(1))
                if 8 <= len(cand) <= 400:
                    candidates.append(cand)
                    continue
            lines = [ln.strip() for ln in tail.splitlines()]
            for ln in lines:
                if not ln:
                    continue
                if ln.startswith("例如"):
                    break
                cand = cleanup_tail_punct(ln)
                if 6 <= len(cand) <= 400:
                    candidates.append(cand)
                break

        if candidates:
            seen = set()
            uniq = []
            for c in candidates:
                if c and c not in seen:
                    seen.add(c)
                    uniq.append(c)
            best = max(uniq, key=len)
            return [best]
        return []

    text = strip_code_fences(text)
    summaries = parse_summary_format(text)
    if summaries:
        return summaries

    events = try_parse_json(text)
    if events:
        seen = set()
        uniq = []
        for e in events:
            e = cleanup_tail_punct(e)
            if e and e not in seen:
                seen.add(e)
                uniq.append(e)
        return uniq

    lines = [l.rstrip() for l in text.splitlines()]
    items, cur = [], None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if any(x in line for x in ["输出格式", "你需要处理的对话如下", "仅供参考", "请根据", "严格遵循"]):
            continue
        is_bul, rest = strip_bullet_prefix(line)
        if is_bul:
            if cur:
                items.append(cleanup_tail_punct(cur))
            cur = rest
        else:
            if cur is not None:
                if line:
                    sep = " " if (cur and not cur.endswith(("，", ",", "（", "(", "：", ":"))) else ""
                    cur = f"{cur}{sep}{line}"
            else:
                if re.match(r"^\s*事件[：:]", line):
                    cur = re.sub(r"^\s*事件[：:]\s*", "", line).strip()
                else:
                    continue
    if cur:
        items.append(cleanup_tail_punct(cur))
    if not items:
        items = split_semicolon_blocks(text)

    out, seen = [], set()
    for it in items:
        it = cleanup_tail_punct(it)
        if it and it not in seen:
            seen.add(it)
            out.append(it)
    return out

def merge_consecutive_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    将连续的相同角色消息合并为一条消息。
    例如: [{"role": "user", "content": "A"}, {"role": "user", "content": "B"}]
    合并为: [{"role": "user", "content": "A\nB"}]
    """
    if not messages:
        return []

    merged = []
    current_role = messages[0]["role"]
    current_content = messages[0]["content"]

    for i in range(1, len(messages)):
        msg = messages[i]
        if msg["role"] == current_role:
            # 合并相同角色的消息
            current_content += "\n" + msg["content"]
        else:
            # 角色不同，保存当前合并的消息，并开始新的合并
            merged.append({"role": current_role, "content": current_content})
            current_role = msg["role"]
            current_content = msg["content"]

    # 添加最后一组消息
    merged.append({"role": current_role, "content": current_content})
    return merged

def split_rounds(messages: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group dialogue messages into rounds: a user turn and the replies to it.

    A round ends when it has an assistant reply and the user speaks again, so
    consecutive user messages share a round and system messages never form one
    on their own. An assistant message that opens the dialogue is a round of its
    own. Every message lands in exactly one round, in order.
    """
    rounds: List[List[Dict[str, Any]]] = []
    for message in messages:
        replied = bool(rounds) and any(m.get("role") == "assistant" for m in rounds[-1])
        if not rounds or (message.get("role") == "user" and replied):
            rounds.append([])
        rounds[-1].append(message)
    return rounds


def chunk_with_context(messages, window_size=3):
    """One chunk per round: up to `window_size` earlier rounds, then the round itself.

    This is how `add()` walks a dialogue, and the shape `add_batch()` expects for
    each of its chunks: the last round is summarised, the rounds before it are
    context.
    """
    rounds = split_rounds(messages)
    return [[m for r in rounds[max(0, i - window_size):i + 1] for m in r]
            for i in range(len(rounds))]



def _cosine_similarity(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Vector dimensions mismatch: {a.shape} vs {b.shape}")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0

    similarity = np.dot(a, b) / (norm_a * norm_b)
    return float(np.clip(similarity, -1.0, 1.0))
