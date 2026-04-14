#!/bin/bash
###############################################################################
# DeepSeek-OCR 一键环境安装脚本（增强版）
# 功能：
#  - 自动创建 Conda 环境
#  - 安装 PyTorch + vLLM + Flash-Attn
#  - 自动下载 DeepSeek-OCR 模型
###############################################################################

set -e
exec > >(tee setup.log) 2>&1

# 彩色输出
GREEN="\033[1;32m"
YELLOW="\033[1;33m"
RED="\033[1;31m"
RESET="\033[0m"

echo -e "${GREEN}============================================================${RESET}"
echo -e "🚀 ${YELLOW}DeepSeek-OCR-Web 环境初始化开始...${RESET}"
echo -e "${GREEN}============================================================${RESET}"

# 检查 Conda
if ! command -v conda &> /dev/null; then
    echo -e "${RED}❌ 未检测到 Conda，请先安装 Miniconda 或 Anaconda。${RESET}"
    exit 1
fi

# 初始化 Conda
source $(conda info --base)/etc/profile.d/conda.sh

# 1️⃣ 创建虚拟环境
echo -e "${YELLOW}>>> Step 1. 创建 Conda 环境 deepseek-ocr${RESET}"
conda create -n deepseek-ocr python=3.12.9 -y
conda activate deepseek-ocr

# 2️⃣ 安装 PyTorch (CUDA 11.8)
echo -e "${YELLOW}>>> Step 2. 安装 PyTorch + CUDA 11.8${RESET}"
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

# 3️⃣ 安装 vLLM
echo -e "${YELLOW}>>> Step 3. 安装本地 vLLM 包${RESET}"
VLLM_PKG="./packages/vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl"
if [ -f "$VLLM_PKG" ]; then
    pip install "$VLLM_PKG"
else
    echo -e "${RED}❌ 未找到 $VLLM_PKG 文件，请检查路径是否正确。${RESET}"
    exit 1
fi

# 4️⃣ 安装 Python 项目依赖
echo -e "${YELLOW}>>> Step 4. 安装 requirements.txt + flash-attn${RESET}"
pip install -r requirements.txt
pip install flash-attn==2.7.3 --no-build-isolation

# 5️⃣ 自动下载模型
echo -e "${YELLOW}>>> Step 5. 自动下载 DeepSeek-OCR 模型${RESET}"
pip install modelscope
mkdir -p ./deepseek-ocr
modelscope download --model deepseek-ai/DeepSeek-OCR --local_dir ./deepseek-ocr || {
    echo -e "${RED}⚠️ 模型下载失败，请检查网络或 modelscope 登录状态。${RESET}"
}


# ✅ 安装完成
echo -e "${GREEN}============================================================${RESET}"
echo -e "🎉 所有依赖和模型已安装完成！"
echo -e "📦 模型路径：./deepseek-ocr"
echo -e "🧾 安装日志：setup.log"
echo -e "${GREEN}============================================================${RESET}"
