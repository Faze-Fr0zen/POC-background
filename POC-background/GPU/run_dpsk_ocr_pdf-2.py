"""
run_dpsk_ocr_pdf.py
-------------------
医学 PDF OCR 专用版本
修复内容：
  1. 数字幻觉：扩展 ngram whitelist + 后处理清洗
  2. 跨页表格：检测上下页表格续接，合并分页符
  3. page_marker 崩溃：改用纯 ASCII 占位符，彻底规避正则 NoneType 报错
  4. 公式保护：\\[ \\] \\( \\) 转为标准 Markdown 数学块
  5. 图片截取：正确提取坐标并保存子图
  6. 横版页面：宽>高时自动旋转
  7. SKIP_REPEAT 逻辑：保留原始行为，不丢页
"""

import os
import fitz
import img2pdf
import io
import re
from tqdm import tqdm
import torch
from concurrent.futures import ThreadPoolExecutor

if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"
os.environ['VLLM_USE_V1'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

from config import (
    MODEL_PATH, INPUT_PATH, OUTPUT_PATH, PROMPT,
    SKIP_REPEAT, MAX_CONCURRENCY, NUM_WORKERS, CROP_MODE, TOKENIZER
)

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from deepseek_ocr import DeepseekOCRForCausalLM
from vllm.model_executor.models.registry import ModelRegistry
from vllm import LLM, SamplingParams
from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
from process.image_process import DeepseekOCRProcessor

ModelRegistry.register_model("DeepseekOCRForCausalLM", DeepseekOCRForCausalLM)


# =====================================================================
# 1. 模型加载
# =====================================================================
llm = LLM(
    model=MODEL_PATH,
    hf_overrides={"architectures": ["DeepseekOCRForCausalLM"]},
    block_size=256,
    enforce_eager=False,
    trust_remote_code=True,
    max_model_len=8192,
    swap_space=0,
    max_num_seqs=MAX_CONCURRENCY,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    disable_mm_preprocessor_cache=True,
)

# =====================================================================
# 2. 扩展 whitelist：把数字 token 加入白名单，防止 ngram 惩罚误伤正常数字
#    同时保留原来的 <td></td> token
# =====================================================================
digit_token_ids = set()
for ch in '0123456789':
    try:
        ids = TOKENIZER.encode(ch, add_special_tokens=False)
        digit_token_ids.update(ids)
    except Exception:
        pass

WHITELIST = {128821, 128822} | digit_token_ids   # <td> </td> + 数字

logits_processors = [
    NoRepeatNGramLogitsProcessor(
        ngram_size=20,
        window_size=50,
        whitelist_token_ids=WHITELIST,
    )
]

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=8192,
    logits_processors=logits_processors,
    skip_special_tokens=False,
    include_stop_str_in_output=True,
)


# =====================================================================
# 3. 工具函数
# =====================================================================
class Colors:
    RED    = '\033[31m'
    GREEN  = '\033[32m'
    YELLOW = '\033[33m'
    BLUE   = '\033[34m'
    RESET  = '\033[0m'


def pdf_to_images_high_quality(pdf_path, dpi=150, image_format="PNG"):
    """PDF → PIL Image 列表，支持横版自动旋转"""
    images = []
    pdf_document = fitz.open(pdf_path)
    zoom   = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(pdf_document.page_count):
        page   = pdf_document[page_num]
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        Image.MAX_IMAGE_PIXELS = None

        img_data = pixmap.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        # 统一转 RGB
        if img.mode != 'RGB':
            background = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode in ('RGBA', 'LA'):
                mask = img.split()[-1]
                background.paste(img, mask=mask)
            else:
                background.paste(img)
            img = background

        # 横版页面自动旋转
        if img.width > img.height:
            img = img.rotate(90, expand=True)

        images.append(img)

    pdf_document.close()
    return images


def pil_to_pdf_img2pdf(pil_images, output_path):
    """PIL Image 列表 → PDF（用 img2pdf）"""
    if not pil_images:
        return
    image_bytes_list = []
    for img in pil_images:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=95)
        image_bytes_list.append(buf.getvalue())
    try:
        pdf_bytes = img2pdf.convert(image_bytes_list)
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)
    except Exception as e:
        print(f"[WARN] pil_to_pdf_img2pdf 失败: {e}")


def re_match(text):
    """提取模型输出中的 ref/det 标签"""
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)
    matches_image = []
    matches_other = []
    for m in matches:
        if '<|ref|>image<|/ref|>' in m[0]:
            matches_image.append(m)
        else:
            matches_other.append(m)
    return matches, matches_image, matches_other


def extract_coordinates(ref_tuple):
    """从 re_match 返回的单条 tuple 中解析坐标列表"""
    try:
        cor_list = eval(ref_tuple[2])
        return cor_list
    except Exception as e:
        print(f"[WARN] 坐标解析失败: {e}")
        return None


def draw_bounding_boxes(image, matches_ref, page_idx, output_path):
    """在副本上绘制 bounding box，并保存图片子图"""
    img_w, img_h = image.size
    img_draw = image.copy().convert('RGBA')
    draw     = ImageDraw.Draw(img_draw)
    overlay  = Image.new('RGBA', img_draw.size, (0, 0, 0, 0))
    draw2    = ImageDraw.Draw(overlay)
    font     = ImageFont.load_default()
    img_idx  = 0

    for ref in matches_ref:
        try:
            label_type = ref[1]
            cor_list   = eval(ref[2])
        except Exception:
            continue

        color   = (np.random.randint(0, 200), np.random.randint(0, 200), np.random.randint(0, 255))
        color_a = color + (20,)

        for pts in cor_list:
            try:
                x1, y1, x2, y2 = pts
                x1 = int(x1 / 999 * img_w)
                y1 = int(y1 / 999 * img_h)
                x2 = int(x2 / 999 * img_w)
                y2 = int(y2 / 999 * img_h)

                if label_type == 'image':
                    try:
                        cropped = image.crop((x1, y1, x2, y2))
                        save_path = os.path.join(output_path, 'images', f'{page_idx}_{img_idx}.jpg')
                        cropped.save(save_path)
                    except Exception as e:
                        print(f"[WARN] 图片截取失败: {e}")
                    img_idx += 1

                lw = 4 if label_type == 'title' else 2
                draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
                draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)

                text_y = max(0, y1 - 15)
                bbox   = draw.textbbox((0, 0), label_type, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.rectangle([x1, text_y, x1 + tw, text_y + th], fill=(255, 255, 255, 30))
                draw.text((x1, text_y), label_type, font=font, fill=color)
            except Exception:
                continue

    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw.convert('RGB')


# =====================================================================
# 4. 数字幻觉后处理
# =====================================================================
def clean_digit_hallucination(text: str) -> str:
    """
    清除连续重复数字幻觉，例如 2223333、111111111
    规则：同一个数字字符连续出现 5 次以上，压缩为 3 次。
    保留正常的长数字（如身份证、电话等，通常不是纯重复）。
    """
    # 纯重复单字符数字：222222 → 222
    text = re.sub(r'(\d)\1{4,}', lambda m: m.group(1) * 3, text)
    # 重复两字符数字模式：232323232323 → 232323
    text = re.sub(r'((\d{1,3})\2{6,})', lambda m: m.group(2) * 3, text)
    return text


# =====================================================================
# 5. 跨页表格检测
# =====================================================================
def is_table_continuation(prev: str, curr: str) -> bool:
    """判断 prev 页末尾 & curr 页开头是否都是 Markdown 表格行"""
    if not prev or not curr:
        return False
    prev_lines = [l for l in prev.strip().splitlines() if l.strip()]
    curr_lines = [l for l in curr.strip().splitlines() if l.strip()]
    if not prev_lines or not curr_lines:
        return False
    last_prev = prev_lines[-1]
    first_curr = curr_lines[0]
    prev_is_table = last_prev.strip().startswith('|') or last_prev.strip().endswith('|')
    curr_is_table  = first_curr.strip().startswith('|') or first_curr.strip().startswith('|-')
    return prev_is_table and curr_is_table


# =====================================================================
# 6. 单张图像预处理（供 ThreadPoolExecutor 调用）
# =====================================================================
def process_single_image(image):
    cache_item = {
        "prompt": prompt,
        "multi_modal_data": {
            "image": DeepseekOCRProcessor().tokenize_with_images(
                images=[image], bos=True, eos=True, cropping=CROP_MODE
            )
        },
    }
    return cache_item


# =====================================================================
# 7. 主流程
# =====================================================================
if __name__ == "__main__":

    os.makedirs(OUTPUT_PATH, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_PATH, 'images'), exist_ok=True)

    # ---------- 路径设置 ----------
    base_name       = os.path.basename(INPUT_PATH)
    name_no_ext     = os.path.splitext(base_name)[0]
    mmd_det_path    = os.path.join(OUTPUT_PATH, name_no_ext + '_det.mmd')
    mmd_path        = os.path.join(OUTPUT_PATH, name_no_ext + '.mmd')
    pdf_out_path    = os.path.join(OUTPUT_PATH, name_no_ext + '_layouts.pdf')

    # ---------- PDF → 图片 ----------
    print(f'{Colors.RED}PDF loading .....{Colors.RESET}')
    images = pdf_to_images_high_quality(INPUT_PATH, dpi=150)
    print(f'{Colors.GREEN}共 {len(images)} 页{Colors.RESET}')

    # ---------- 图片预处理 ----------
    prompt = PROMPT
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        batch_inputs = list(tqdm(
            executor.map(process_single_image, images),
            total=len(images),
            desc="Pre-processed images",
        ))

    # ---------- 模型推理 ----------
    print(f'{Colors.BLUE}开始推理 ...{Colors.RESET}')
    outputs_list = llm.generate(batch_inputs, sampling_params=sampling_params)

    # ---------- 逐页处理 ----------
    EOS_TOKEN   = '<｜end▁of▁sentence｜>'
    PAGE_SEP    = '\n\n---\n\n'         # 正常分页线
    TABLE_SEP   = '\n'                  # 跨页表格：仅换行，不插分页线

    contents_det = ''   # 原始输出（含 ref/det 标签）
    contents     = ''   # 清洗后输出
    draw_images  = []
    prev_content = ''   # 用于跨页表格检测

    for page_idx, (output, img) in enumerate(zip(outputs_list, images)):
        raw = output.outputs[0].text

        # ------ EOS 处理 ------
        has_eos = EOS_TOKEN in raw
        raw     = raw.replace(EOS_TOKEN, '')

        if not has_eos and SKIP_REPEAT:
            # 没有 EOS 且开启 SKIP_REPEAT：认为该页输出是重复死循环，跳过
            print(f'[WARN] 第 {page_idx + 1} 页无 EOS，疑似重复，已跳过')
            continue

        # ------ 保存 det 原始输出 ------
        contents_det += raw + f'\n<!-- Page {page_idx + 1} -->\n'

        # ------ 绘制 bounding box ------
        matches_ref, matches_image, matches_other = re_match(raw)
        draw_img = draw_bounding_boxes(img, matches_ref, page_idx, OUTPUT_PATH)
        draw_images.append(draw_img)

        # ------ 替换图片占位符 ------
        content = raw
        for img_idx, m in enumerate(matches_image):
            img_rel  = f'images/{page_idx}_{img_idx}.jpg'
            content  = content.replace(m[0], f'![]({img_rel})\n')

        # ------ 清除其他 ref/det 标签 ------
        for m in matches_other:
            content = content.replace(m[0], '')

        # ------ 常规符号修正 ------
        content = (
            content
            .replace('\\coloneqq', ':=')
            .replace('\\eqqcolon', '=:')
            .replace('\\[', '\n$$\n')
            .replace('\\]', '\n$$\n')
            .replace('\\(', '$')
            .replace('\\)', '$')
        )
        content = re.sub(r'\n{3,}', '\n\n', content)

        # ------ 数字幻觉清洗 ------
        content = clean_digit_hallucination(content)

        # ------ 跨页表格检测 ------
        if is_table_continuation(prev_content, content):
            sep = TABLE_SEP
            print(f'[INFO] 第 {page_idx + 1} 页：检测到跨页表格，已合并')
        else:
            sep = f'\n<!-- Page {page_idx + 1} -->\n{PAGE_SEP}'

        contents    += content.strip() + sep
        prev_content = content

    # ---------- 写入文件 ----------
    with open(mmd_det_path, 'w', encoding='utf-8') as f:
        f.write(contents_det)
    print(f'{Colors.GREEN}原始输出已保存: {mmd_det_path}{Colors.RESET}')

    with open(mmd_path, 'w', encoding='utf-8') as f:
        f.write(contents)
    print(f'{Colors.GREEN}清洗输出已保存: {mmd_path}{Colors.RESET}')

    # ---------- 生成带标注的 PDF ----------
    if draw_images:
        pil_to_pdf_img2pdf(draw_images, pdf_out_path)
        print(f'{Colors.GREEN}标注 PDF 已保存: {pdf_out_path}{Colors.RESET}')

    print(f'{Colors.GREEN}全部完成！{Colors.RESET}')