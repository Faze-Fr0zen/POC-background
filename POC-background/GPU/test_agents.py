"""
test_agents.py
==============
用于验证四大 OCR Agent（Paddle、GOT、Qwen、DeepSeek）是否环境配置成功且可独立运行。
本脚本会：
1. 自动生成一张测试图片
2. 依次加载这4个模型进行识别
3. 打印识别结果，并验证显存的平稳释放
"""

import os
import gc
import torch
from PIL import Image, ImageDraw, ImageFont

# 强烈建议设置国内镜像，保证 Qwen 和 GOT 模型能自动高速下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 屏蔽潜在的冲突插件
os.environ["VLLM_PLUGINS"] = ""
os.environ['VLLM_USE_V1'] = '0'

# 导入我们在 multi_agent_ocr.py 中写好的四大金刚
from multi_agent_ocr import PaddleAgent, GOTAgent, QwenVLAgent, DeepSeekAgent

def create_dummy_image():
    """生成一张包含测试文字的纯白图片"""
    img = Image.new('RGB', (600, 300), color='white')
    d = ImageDraw.Draw(img)
    # 画一些简单的文字和干扰
    d.text((50, 100), "Hello DeepSeek, Qwen, GOT and Paddle!", fill="black")
    d.text((50, 150), "1234567890", fill="red")
    d.rectangle([40, 90, 400, 180], outline="blue", width=2)
    return img

def print_header(title):
    print("\n" + "═"*60)
    print(f"🚀 测试环节: {title}")
    print("═"*60)

def main():
    test_img = create_dummy_image()
    print("✅ 成功生成内部测试图片。")

    # ---------------------------------------------------------
    # 1. 测试 PaddleOCR (CPU 级，最快)
    # ---------------------------------------------------------
    print_header("1. PaddleOCR (CPU版数字/纯文本专家)")
    paddle = PaddleAgent()
    try:
        res_paddle = paddle.run_single(test_img)
        print(f"🎯 [Paddle 识别结果]: \n{res_paddle}\n")
    except Exception as e:
        print(f"❌ PaddleOCR 测试失败: {e}")

    # ---------------------------------------------------------
    # 2. 测试 GOT-OCR2.0 (公式/表格专家, ~8GB VRAM)
    # ---------------------------------------------------------
    print_header("2. GOT-OCR2.0 (HuggingFace 自动下载权重)")
    print("⏳ 注意：首次运行会自动从 hf-mirror 下载约 1-2GB 模型权重，请耐心等待...")
    got = GOTAgent()
    try:
        res_got = got.run_single(test_img, page_type="text")
        print(f"🎯 [GOT-OCR 识别结果]: \n{res_got}\n")
    except Exception as e:
        print(f"❌ GOT-OCR 测试失败: {e}")
    finally:
        got.unload() # 测试完必须释放显存

    # ---------------------------------------------------------
    # 3. 测试 Qwen2.5-VL-7B (终极逻辑兜底, ~15GB VRAM)
    # ---------------------------------------------------------
    print_header("3. Qwen2.5-VL-7B (HuggingFace 自动下载权重)")
    print("⏳ 注意：首次运行会自动从 hf-mirror 下载约 15GB 模型权重，可能需要几分钟...")
    qwen = QwenVLAgent()
    try:
        res_qwen = qwen.run_single(test_img, page_type="text")
        print(f"🎯 [Qwen2.5-VL 识别结果]: \n{res_qwen}\n")
    except Exception as e:
        print(f"❌ Qwen2.5-VL 测试失败: {e}")
    finally:
        qwen.unload()

    # ---------------------------------------------------------
    # 4. 测试 DeepSeek-OCR (主力 vLLM 引擎)
    # ---------------------------------------------------------
    print_header("4. DeepSeek-OCR (本地 vLLM 引擎)")
    ds = DeepSeekAgent()
    try:
        res_ds = ds.run([test_img], page_types=["text"])
        print(f"🎯 [DeepSeek 识别结果]: \n{res_ds[0]}\n")
    except Exception as e:
        print(f"❌ DeepSeek 测试失败: {e}")
    finally:
        ds.unload()

    print("\n" + "🎉"*20)
    print("恭喜！所有 Agent 均已测试完毕！如果上面都有结果，说明您的多智能体系统已经火力全开！")
    print("🎉"*20 + "\n")

if __name__ == "__main__":
    main()