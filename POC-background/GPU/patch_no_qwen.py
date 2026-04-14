"""
去掉 Qwen 依赖，空输出页改由 GOT 兜底
"""
import re

path = "/root/autodl-tmp/deepseek-ocr-http/multi_agent_ocr.py"
with open(path, "r") as f:
    code = f.read()

# 1. decide_fallback: empty_output 改用 got 而不是 qwen
code = code.replace(
    'if "empty_output" in issues:\n            return "qwen"',
    'if "empty_output" in issues:\n            return "got"'
)

# 2. 主流程：qwen_queue 合并到 got_queue，不再单独处理
old_qwen_block = '''    # ── Step 5c: Qwen2.5-VL（GPU，终极兜底）────────────────
    if qwen_queue:
        qwen = QwenVLAgent()
        qwen_results = qwen.run_batch(qwen_queue)
        for idx, fallback_text in qwen_results.items():
            pr = page_results[idx]
            final_text, source = fuser.fuse(pr.clean_text, fallback_text, pr.issues, pr.page_type)
            pr.clean_text, pr.agent_used = final_text, source
            if source == "fallback":
                pr.quality, pr.issues = inspector.inspect(final_text, pr.page_type, True)
            cache.save(pr)
        qwen.unload()'''

new_qwen_block = '''    # ── Step 5c: 空输出页 → 追加到 GOT 队列（已无 Qwen）────
    if qwen_queue:
        log.info(f"空输出页 {len(qwen_queue)} 页，追加到 GOT 处理")
        got_queue.extend(qwen_queue)  # qwen_queue 格式与 got_queue 相同'''

code = code.replace(old_qwen_block, new_qwen_block)

# 3. GOT 块移到 qwen 替换块之后（顺序已正确，无需改动）
# 验证替换
assert 'return "got"' in code, "❌ fallback 替换失败"
assert '追加到 GOT 处理' in code, "❌ qwen_queue 替换失败"

with open(path, "w") as f:
    f.write(code)
print("✅ 补丁应用成功")
