"""
multi_agent_ocr.py
==================
医学 PDF 多 Agent OCR 协作流水线 (支持超长文档流式切分)

Agent 分工：
  主力  : DeepSeek-OCR   — 处理所有页面
  备用A : PaddleOCR      — CPU，无显存占用，修复数字幻觉/纯文字失败页
  备用B : GOT-OCR2.0     — GPU ~8GB，修复公式/表格失败页
  备用C : Qwen2.5-VL-7B  — GPU ~16GB，终极兜底，处理完全空输出页

显存调度与切分策略：
  - PAGE_BATCH_SIZE 限制每次丢给大模型的页数，防 300+ 页 PDF 撑爆显存
  - DeepSeek 主跑完毕后彻底释放显存
  - GOT / Qwen 按需加载，用完立即释放
  - PaddleOCR 始终在 CPU，不参与显存竞争
  - 每页结果实时缓存到 {output}/.cache/page_NNNN.json，支持断点续传
"""

import os
# 🌟 核心修复：必须在引入任何深度学习库之前设置环境变量，彻底掐断 paddlex 的 ernie45 伪报错
os.environ["VLLM_PLUGINS"] = ""  
os.environ['VLLM_USE_V1'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

import io, re, gc, json, time, logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple

import torch
import fitz
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("MultiAgentOCR")

from config import MODEL_PATH, NUM_WORKERS, TOKENIZER, MAX_CONCURRENCY, CROP_MODE

# 🌟 核心优化：单份超长 PDF 的切分批次大小。将单本 PDF 拆分为 8页/批，防止 OOM
PAGE_BATCH_SIZE = 8

# ═══════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════
@dataclass
class PageResult:
    page_idx:    int
    page_type:   str        # text / formula / table / image / mixed
    raw_text:    str        # 主力模型原始输出
    clean_text:  str        # 清洗后文本
    has_eos:     bool
    quality:     str        # pass / warn / fail
    issues:      List[str] = field(default_factory=list)
    agent_used:  str = "deepseek"
    fallback_texts: Dict[str, str] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════
# 工具：PDF → 单页图片动态提取
# ═══════════════════════════════════════════════════════════
def get_page_image(doc: fitz.Document, page_num: int, dpi: int = 150) -> Image.Image:
    """
    按需提取单页图片，不再一次性加载全部。
    直接在内存中转为 PIL 图片，省去了保存临时 pdf 文件的硬盘 I/O。
    """
    page = doc[page_num]
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    if img.mode != 'RGB':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img)
        img = bg
        
    # 自动识别横排页面并转正
    if img.width > img.height:
        img = img.rotate(90, expand=True)
    return img

def release_gpu():
    """释放 GPU 显存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    log.info(f"显存已释放，当前剩余: "
             f"{torch.cuda.memory_reserved() / 1024**3:.1f}GB reserved")


# ═══════════════════════════════════════════════════════════
# 页面分类器（PyMuPDF，纯 CPU）
# ═══════════════════════════════════════════════════════════
class PageClassifier:
    FORMULA_CHARS = set('∫∑∂∏∇αβγδεζηθλμνξπρστυφχψωΩΓΔΛΦΨ→←↔±≤≥≠≈∞')

    def classify_all(self, pdf_path: str) -> List[str]:
        doc   = fitz.open(pdf_path)
        types = []
        for page in doc:
            raw    = page.get_text()
            blocks = page.get_text("dict")["blocks"]
            has_img   = any(b["type"] == 1 for b in blocks)
            text_len  = len(raw.strip())
            
            try:
                tbl_cnt = len(page.find_tables().tables)
            except Exception:
                tbl_cnt = 1 if raw.count('|') > 8 else 0
                
            fscore = sum(raw.count(c) for c in self.FORMULA_CHARS)
            fscore += len(re.findall(r'[A-Za-z]_?\{?\d', raw))
            fscore += len(re.findall(r'\\[a-zA-Z]+', raw))

            if tbl_cnt > 0 and text_len > 20:
                types.append("table")
            elif has_img and text_len < 30:
                types.append("image")
            elif fscore >= 6:
                types.append("formula")
            elif has_img and fscore >= 3:
                types.append("mixed")
            else:
                types.append("text")
        doc.close()
        return types


# ═══════════════════════════════════════════════════════════
# 质量检测器
# ═══════════════════════════════════════════════════════════
class QualityInspector:
    def inspect(self, text: str, page_type: str, has_eos: bool) -> Tuple[str, List[str]]:
        issues = []
        if not has_eos:
            issues.append("no_eos")
        if len(text.strip()) < 15:
            issues.append("empty_output")
        if re.search(r'(\d)\1{4,}', text):
            issues.append("digit_hallucination")
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if len(lines) > 6 and len(set(lines)) / len(lines) < 0.35:
            issues.append("line_repetition")
        if page_type == "formula" and not re.search(r'[\$\\∫∑=\+\-]', text):
            issues.append("formula_missing")
        if page_type == "table" and text.count('|') < 3:
            issues.append("table_missing")

        if not issues:
            return "pass", []
        if any(i in issues for i in ["empty_output", "no_eos", "line_repetition"]):
            return "fail", issues
        return "warn", issues

    def decide_fallback(self, issues: List[str], page_type: str) -> str:
        if "empty_output" in issues:
            return "got"
        if page_type in ("formula", "table") and \
           any(i in issues for i in ["formula_missing", "table_missing", "no_eos"]):
            return "got"
        if "digit_hallucination" in issues or page_type == "text":
            return "paddle"
        return "qwen"


# ═══════════════════════════════════════════════════════════
# Agent A — DeepSeek-OCR（主力）
# ═══════════════════════════════════════════════════════════
class DeepSeekAgent:
    PROMPTS = {
        "text":    "<image>\n<|grounding|>Convert the document to markdown.",
        "formula": "<image>\nFree OCR.",
        "table":   "<image>\n<|grounding|>Convert the table to markdown table format with all cells preserved.",
        "image":   "<image>\n<|grounding|>OCR this image and describe any figures.",
        "mixed":   "<image>\n<|grounding|>Convert the document to markdown.",
    }
    CROP_MAP = {
        "text": True, "formula": False,
        "table": False, "image": True, "mixed": True,
    }
    EOS = '<｜end▁of▁sentence｜>'

    def __init__(self):
        self._llm = None

    def _load(self):
        if self._llm is not None:
            return
        from vllm import LLM
        from vllm.model_executor.models.registry import ModelRegistry
        from deepseek_ocr import DeepseekOCRForCausalLM
        ModelRegistry.register_model("DeepseekOCRForCausalLM", DeepseekOCRForCausalLM)
        log.info("加载 DeepSeek-OCR...")
        self._llm = LLM(
            model=MODEL_PATH,
            hf_overrides={"architectures": ["DeepseekOCRForCausalLM"]},
            block_size=256,
            enforce_eager=False,
            trust_remote_code=True,
            max_model_len=8192,
            swap_space=0,
            max_num_seqs=MAX_CONCURRENCY,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.75, # 限制显存占比
            disable_mm_preprocessor_cache=True,
        )
        log.info("DeepSeek-OCR 加载完成")

    def _build_whitelist(self) -> set:
        wl = {128821, 128822}
        for ch in '0123456789':
            try:
                wl.update(TOKENIZER.encode(ch, add_special_tokens=False))
            except Exception:
                pass
        return wl

    def _make_params(self):
        from vllm import SamplingParams
        from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
        lp = [NoRepeatNGramLogitsProcessor(
            ngram_size=20, window_size=50,
            whitelist_token_ids=self._build_whitelist()
        )]
        return SamplingParams(
            temperature=0.1, 
            top_p=0.9,
            max_tokens=2048, # 限制单页字数
            repetition_penalty=1.10,
            logits_processors=lp,
            skip_special_tokens=True,
            include_stop_str_in_output=False,
        )

    def run(self, images: List[Image.Image], page_types: List[str]) -> List[str]:
        from process.image_process import DeepseekOCRProcessor
        self._load()
        params = self._make_params()

        def _prep(args):
            idx, (img, ptype) = args
            prompt    = self.PROMPTS.get(ptype, self.PROMPTS["text"])
            crop_mode = self.CROP_MAP.get(ptype, True)
            feat = DeepseekOCRProcessor().tokenize_with_images(
                images=[img], bos=True, eos=True, cropping=crop_mode
            )
            return idx, {"prompt": prompt, "multi_modal_data": {"image": feat}}

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            preprocessed = list(tqdm(
                pool.map(_prep, enumerate(zip(images, page_types))),
                total=len(images), desc="DeepSeek 预处理"
            ))
        preprocessed.sort(key=lambda x: x[0])
        inputs = [x[1] for x in preprocessed]

        outputs = self._llm.generate(inputs, params)
        return [o.outputs[0].text if o.outputs else "" for o in outputs]

    def unload(self):
        if self._llm is not None:
            del self._llm
            self._llm = None
            release_gpu()
            log.info("DeepSeek-OCR 已卸载")


# ═══════════════════════════════════════════════════════════
# Agent B — PaddleOCR（CPU，始终可用）
# ═══════════════════════════════════════════════════════════
class PaddleAgent:
    def __init__(self):
        self._ocr = None

    def _load(self):
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang='ch', use_gpu=False, show_log=False)
            log.info("PaddleOCR 加载完成（CPU模式）")
        except ImportError:
            log.warning("PaddleOCR 未安装，跳过。pip install paddleocr")
            self._ocr = None

    def run_single(self, image: Image.Image) -> str:
        self._load()
        if self._ocr is None:
            return ""
        import numpy as np
        img_np = np.array(image)
        try:
            result = self._ocr.ocr(img_np, cls=True)
            if not result or not result[0]:
                return ""
            lines = []
            for line in result[0]:
                if line and len(line) >= 2:
                    text_info = line[1]
                    if isinstance(text_info, (list, tuple)) and len(text_info) >= 1:
                        lines.append(str(text_info[0]))
            return "\n".join(lines)
        except Exception as e:
            log.warning(f"PaddleOCR 识别失败: {e}")
            return ""

    def run_batch(self, items: List[Tuple[int, Image.Image]]) -> Dict[int, str]:
        results = {}
        for idx, img in tqdm(items, desc="PaddleOCR 校验"):
            results[idx] = self.run_single(img)
        return results


# ═══════════════════════════════════════════════════════════
# Agent C — GOT-OCR2.0（专攻公式/表格）
# ═══════════════════════════════════════════════════════════
class GOTAgent:
    MODEL_ID = "ucaslcl/GOT-OCR2_0"

    def __init__(self):
        self._model     = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer as HFTokenizer
            log.info("加载 GOT-OCR2.0（~8GB）...")
            self._tokenizer = HFTokenizer.from_pretrained(self.MODEL_ID, trust_remote_code=True)
            self._model = AutoModel.from_pretrained(
                self.MODEL_ID, trust_remote_code=True, low_cpu_mem_usage=True,
                device_map='cuda', use_safetensors=True, pad_token_id=self._tokenizer.eos_token_id,
            ).eval().cuda()
        except Exception as e:
            log.warning(f"GOT-OCR2.0 加载失败: {e}")
            self._model = None

    def run_single(self, image: Image.Image, page_type: str) -> str:
        self._load()
        if self._model is None:
            return ""
        try:
            tmp_path = "/tmp/got_tmp_page.png"
            image.save(tmp_path)
            ocr_type = "format" if page_type in ("formula", "table") else "ocr"
            result = self._model.chat(self._tokenizer, tmp_path, ocr_type=ocr_type)
            return result if isinstance(result, str) else ""
        except Exception as e:
            log.warning(f"GOT-OCR2.0 识别失败: {e}")
            return ""

    def run_batch(self, items: List[Tuple[int, Image.Image, str]]) -> Dict[int, str]:
        results = {}
        for idx, img, ptype in tqdm(items, desc="GOT-OCR 修复"):
            results[idx] = self.run_single(img, ptype)
        return results

    def unload(self):
        if self._model is not None:
            del self._model, self._tokenizer
            self._model = self._tokenizer = None
            release_gpu()
            log.info("GOT-OCR2.0 已卸载")


# ═══════════════════════════════════════════════════════════
# Agent D — Qwen2.5-VL-7B（终极兜底）
# ═══════════════════════════════════════════════════════════
class QwenVLAgent:
    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(self):
        self._model     = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            log.info("加载 Qwen2.5-VL-7B（~16GB）...")
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.MODEL_ID, torch_dtype=torch.float16, device_map="cuda"
            ).eval()
            self._processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        except Exception as e:
            log.warning(f"Qwen2.5-VL-7B 加载失败: {e}")
            self._model = None

    def run_single(self, image: Image.Image, page_type: str) -> str:
        self._load()
        if self._model is None:
            return ""
        try:
            from qwen_vl_utils import process_vision_info
            prompt_map = {
                "formula": "请将图片中所有数学公式转为LaTeX格式，其余内容转为Markdown。",
                "table":   "请将图片中的表格转为Markdown表格格式，保留所有单元格内容。",
                "image":   "请描述图片内容并提取其中所有文字。",
            }
            user_prompt = prompt_map.get(page_type, "请将图片中的所有内容转为Markdown格式，保留原始结构。")
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user_prompt}]}]
            text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._processor(
                text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
            ).to("cuda")
            with torch.no_grad():
                output_ids = self._model.generate(**inputs, max_new_tokens=4096)
            generated = output_ids[:, inputs.input_ids.shape[1]:]
            return self._processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        except Exception as e:
            log.warning(f"Qwen2.5-VL 识别失败: {e}")
            return ""

    def run_batch(self, items: List[Tuple[int, Image.Image, str]]) -> Dict[int, str]:
        results = {}
        for idx, img, ptype in tqdm(items, desc="Qwen2.5-VL 兜底"):
            results[idx] = self.run_single(img, ptype)
        return results

    def unload(self):
        if self._model is not None:
            del self._model, self._processor
            self._model = self._processor = None
            release_gpu()
            log.info("Qwen2.5-VL 已卸载")


# ═══════════════════════════════════════════════════════════
# 文本融合与后处理
# ═══════════════════════════════════════════════════════════
class TextFuser:
    def fuse(self, primary: str, fallback: str, issues: List[str], page_type: str) -> Tuple[str, str]:
        p, f = primary.strip(), fallback.strip()
        if not f:
            return self._clean(p), "deepseek"
        if "digit_hallucination" in issues or "line_repetition" in issues:
            if len(f) > 20: return self._clean(f), "fallback"
        if "empty_output" in issues and len(f) > 20:
            return self._clean(f), "fallback"
        if page_type == "formula" and len(f) > len(p) * 1.2:
            return self._clean(f), "fallback"
        if page_type == "table" and f.count('|') > p.count('|') * 1.3:
            return self._clean(f), "fallback"
        return self._clean(p), "deepseek"

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r'<\|ref\|>.*?<\|/ref\|><\|det\|>.*?<\|/det\|>', '', text, flags=re.DOTALL)
        text = text.replace('\\[', '\n$$\n').replace('\\]', '\n$$\n')
        text = text.replace('\\(', '$').replace('\\)', '$')
        text = re.sub(r'(\d)\1{4,}', lambda m: m.group(1) * 3, text)
        text = re.sub(r'([a-zA-Z0-9\u4e00-\u9fa5]+)(?:\s+\1){3,}', r'\1', text)
        return text.strip()


class StructurePostProcessor:
    """
    负责最终全局的结构化修复，包括全局表格缝合、标题层级规范、残留 HTML 清理
    """
    def process(self, full_text: str) -> str:
        text = self._fix_tables(full_text)
        text = self._fix_headings(text)
        text = self._fix_math_blocks(text)
        text = self._clean_html_tags(text)
        text = self._fix_whitespace(text)
        return text

    @staticmethod
    def _fix_tables(text: str) -> str:
        lines  = text.splitlines()
        result = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if '|' in line and line.strip().startswith('|'):
                table_lines = []
                while i < len(lines) and '|' in lines[i] and lines[i].strip():
                    table_lines.append(lines[i])
                    i += 1
                parsed = []
                for tl in table_lines:
                    cells = [c.strip() for c in tl.strip().strip('|').split('|')]
                    parsed.append(cells)
                max_cols = max(len(r) for r in parsed) if parsed else 0
                fixed = []
                for row_idx, cells in enumerate(parsed):
                    cells += [''] * (max_cols - len(cells))
                    is_sep = all(re.match(r'^:?-+:?$', c.strip()) or c.strip() == '' for c in cells)
                    if is_sep:
                        fixed.append('| ' + ' | '.join(['---'] * max_cols) + ' |')
                    else:
                        fixed.append('| ' + ' | '.join(cells) + ' |')
                    if row_idx == 0 and (len(parsed) < 2 or not all(re.match(r'^:?-+:?$', c.strip()) or c.strip() == '' for c in parsed[1])):
                        fixed.append('| ' + ' | '.join(['---'] * max_cols) + ' |')
                result.extend(fixed)
            else:
                result.append(line)
                i += 1
        return '\n'.join(result)

    @staticmethod
    def _fix_headings(text: str) -> str:
        def fix_heading(m):
            level = min(len(m.group(1)), 4)
            return '#' * level + ' ' + m.group(2)
        return re.sub(r'^(#{1,6})\s+(.+)$', fix_heading, text, flags=re.MULTILINE)

    @staticmethod
    def _fix_math_blocks(text: str) -> str:
        def fix_block(m):
            return f'\n\n$$\n{m.group(1).strip()}\n$$\n\n'
        text = re.sub(r'\$\$\s*(.*?)\s*\$\$', fix_block, text, flags=re.DOTALL)
        text = re.sub(r'\$\s+(.+?)\s+\$', r'$\1$', text)
        return text

    @staticmethod
    def _clean_html_tags(text: str) -> str:
        # 提取被分页打断的 HTML 表格进行统一拼接
        pattern_html = r'<table[^>]*>(.*?)</table>'
        def repl_html_table(match):
            inner = match.group(1)
            page_markers = re.findall(r'<!-- PAGE_\d+ -->', inner)
            inner = re.sub(r'<!-- PAGE_\d+ -->', '', inner)
            trs = re.findall(r'<tr[^>]*>(.*?)</tr>', inner, re.DOTALL | re.IGNORECASE)
            if not trs: return ""
            md_table = []
            max_cols = 0
            parsed_rows = []
            for tr in trs:
                cells = re.findall(r'<(td|th)[^>]*>(.*?)</\1>', tr, re.DOTALL | re.IGNORECASE)
                cleaned_cells = []
                for tag, content in cells:
                    content = re.sub(r'<(br|p|/p|div|/div)[^>]*>', ' ', content, flags=re.IGNORECASE)
                    content = re.sub(r'<[^>]+>', '', content).replace('\n', ' ').replace('|', '&#124;').strip()
                    cleaned_cells.append(content)
                parsed_rows.append(cleaned_cells)
                if len(cleaned_cells) > max_cols: max_cols = len(cleaned_cells)
            for i, cells in enumerate(parsed_rows):
                cells += [''] * (max_cols - len(cells)) 
                md_table.append('| ' + ' | '.join(cells) + ' |')
                if i == 0:
                    md_table.append('|' + '|'.join(['---'] * max_cols) + '|')
            res = '\n\n' + '\n'.join(md_table) + '\n\n'
            if page_markers:
                res += '\n\n'.join(page_markers) + '\n\n'
            return res
            
        text = re.sub(pattern_html, repl_html_table, text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'</?(table|tbody|tr|td|th|p|b|span|div|sup|sub|br)[^>]*>', ' ', text, flags=re.IGNORECASE)
        text = text.replace('&lt;', '<').replace('&gt;', '>') \
                   .replace('&amp;', '&').replace('&nbsp;', ' ')
        return text

    @staticmethod
    def _fix_whitespace(text: str) -> str:
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+\n', '\n', text)
        return text.strip()


# ═══════════════════════════════════════════════════════════
# 断点缓存与合并
# ═══════════════════════════════════════════════════════════
class PageCache:
    def __init__(self, cache_dir: str):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, pr: PageResult):
        with open(self.dir / f"page_{pr.page_idx:04d}.json", 'w', encoding='utf-8') as f:
            json.dump(asdict(pr), f, ensure_ascii=False, indent=2)

    def load(self, idx: int) -> Optional[PageResult]:
        p = self.dir / f"page_{idx:04d}.json"
        if not p.exists(): return None
        try:
            with open(p, 'r', encoding='utf-8') as f:
                return PageResult(**json.load(f))
        except Exception:
            return None

    def exists(self, idx: int) -> bool:
        return (self.dir / f"page_{idx:04d}.json").exists()


class Merger:
    def merge(self, results: List[PageResult]) -> str:
        chunks = []
        for pr in sorted(results, key=lambda x: x.page_idx):
            text = pr.clean_text or f"<!-- 第 {pr.page_idx+1} 页：识别为空 -->"
            page_marker = f'\n\n<!-- PAGE_{pr.page_idx+1} -->\n\n'
            chunks.append(text + page_marker)
        return "".join(chunks)


# ═══════════════════════════════════════════════════════════
# 主流线线：【处理单份 PDF 并内置切分】
# ═══════════════════════════════════════════════════════════
def process_pdf(
    pdf_path:    str,
    output_dir:  str,
    skip_cached: bool = True,
) -> str:
    t0       = time.time()
    name     = Path(pdf_path).stem
    out_dir  = Path(output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(exist_ok=True)
    cache    = PageCache(str(out_dir / ".cache"))

    log.info(f"{'='*60}\n开始处理: {name}.pdf")

    classifier = PageClassifier()
    inspector  = QualityInspector()
    fuser      = TextFuser()
    merger     = Merger()
    docling_pp = StructurePostProcessor()

    log.info("Step 1: 页面分类...")
    page_types = classifier.classify_all(pdf_path)
    total      = len(page_types)

    page_results: Dict[int, PageResult] = {}
    doc = fitz.open(pdf_path)
    
    # ── Step 2 & 3: 流式切分读取与 DeepSeek 主力推理 ────────
    log.info(f"Step 2: 开始流式切分与识别，共 {total} 页，每批 {PAGE_BATCH_SIZE} 页...")
    ds_agent = DeepSeekAgent()
    
    for batch_start in range(0, total, PAGE_BATCH_SIZE):
        batch_end = min(batch_start + PAGE_BATCH_SIZE, total)
        need_ocr_idx = []
        batch_images = []
        batch_ptypes = []
        
        for idx in range(batch_start, batch_end):
            if skip_cached and cache.exists(idx):
                pr = cache.load(idx)
                if pr and pr.quality in ("pass", "warn"):
                    page_results[idx] = pr
                    continue
            
            # 动态提取当前页图片，精准控制内存
            img = get_page_image(doc, idx)
            batch_images.append(img)
            batch_ptypes.append(page_types[idx])
            need_ocr_idx.append(idx)
            
        if not need_ocr_idx:
            continue
            
        log.info(f"主力识别: 正在处理第 {batch_start+1} - {batch_end} 页...")
        raw_texts = ds_agent.run(batch_images, batch_ptypes)
        
        # 实时落盘，边解析边缓存
        for idx, raw, ptype in zip(need_ocr_idx, raw_texts, batch_ptypes):
            has_eos = '<｜end▁of▁sentence｜>' in raw
            clean   = TextFuser._clean(raw)
            quality, issues = inspector.inspect(clean, ptype, has_eos)
            pr = PageResult(
                page_idx=idx, page_type=ptype,
                raw_text=raw, clean_text=clean,
                has_eos=has_eos, quality=quality, issues=issues,
                agent_used="deepseek",
            )
            page_results[idx] = pr
            cache.save(pr)
            
        # 及时释放本批次的图片内存
        del batch_images
        gc.collect()

    ds_agent.unload()  # 主力识别完毕，彻底释放显存

    # ── Step 4: 质量检测 → 分配备用 Agent ──────────────────
    paddle_queue: List[Tuple[int, Image.Image]]               = []
    got_queue:    List[Tuple[int, Image.Image, str]]          = []
    qwen_queue:   List[Tuple[int, Image.Image, str]]          = []

    for idx, pr in page_results.items():
        if pr.quality == "pass":
            continue
        fallback_agent = inspector.decide_fallback(pr.issues, pr.page_type)
        log.info(f"  第 {idx+1} 页 [{pr.page_type}] 问题={pr.issues} → 分配给 {fallback_agent}")
        
        img = get_page_image(doc, idx)
        if fallback_agent == "paddle":
            paddle_queue.append((idx, img))
        elif fallback_agent == "got":
            got_queue.append((idx, img, pr.page_type))
        else:
            qwen_queue.append((idx, img, pr.page_type))
            
    doc.close() # 此时可以关闭 PDF，后续操作都在内存图片上进行
    log.info(f"备用分配: PaddleOCR={len(paddle_queue)} GOT={len(got_queue)} Qwen={len(qwen_queue)}")

    # ── Step 5a: PaddleOCR（CPU，无需等 GPU 释放）──────────
    if paddle_queue:
        paddle = PaddleAgent()
        paddle_results = paddle.run_batch(paddle_queue)
        for idx, fallback_text in paddle_results.items():
            pr = page_results[idx]
            final_text, source = fuser.fuse(pr.clean_text, fallback_text, pr.issues, pr.page_type)
            pr.clean_text, pr.agent_used = final_text, source
            if source == "fallback":
                pr.quality, pr.issues = inspector.inspect(final_text, pr.page_type, True)
            cache.save(pr)
        del paddle

    got_queue.extend(qwen_queue)  # 空输出页一并交给 GOT
    # ── Step 5b: GOT-OCR2.0（GPU，按需加载）────────────────
    if got_queue:
        got = GOTAgent()
        got_results = got.run_batch(got_queue)
        for idx, fallback_text in got_results.items():
            pr = page_results[idx]
            final_text, source = fuser.fuse(pr.clean_text, fallback_text, pr.issues, pr.page_type)
            pr.clean_text, pr.agent_used = final_text, source
            if source == "fallback":
                pr.quality, pr.issues = inspector.inspect(final_text, pr.page_type, True)
            cache.save(pr)
        got.unload()

    # ── Step 5c: 空输出页 → 追加到 GOT 队列（已无 Qwen）────
    if qwen_queue:
        log.info(f"空输出页 {len(qwen_queue)} 页，追加到 GOT 处理")
        got_queue.extend(qwen_queue)  # qwen_queue 格式与 got_queue 相同

    # ── Step 6: 合并输出与全局后处理 ──────────────────────────
    log.info("Step 6: 合并输出并执行全局结构化清洗...")
    # 把所有带 <!-- PAGE_X --> 隐形标签的字符串合为一个超级长串
    full_text = merger.merge(list(page_results.values()))

    mmd_path = out_dir / f"{name}.mmd"
    with open(mmd_path, 'w', encoding='utf-8') as f:
        f.write(full_text)

    # 在全局视角下清洗表格，跨页表格完美拼合
    final_text = docling_pp.process(full_text)
    
    # 将隐藏的跨页标签还原成标准的 Markdown 分割线
    def replace_page_marker(match):
        page_num = re.search(r'\d+', match.group(0)).group()
        return f'\n\n---\n**第 {page_num} 页**\n---\n\n'
        
    final_text = re.sub(r'<!-- PAGE_\d+ -->', replace_page_marker, final_text)

    final_path = out_dir / f"{name}_final.mmd"
    with open(final_path, 'w', encoding='utf-8') as f:
        f.write(final_text)

    # ── 报告 ──────────────────────────────────────────────────
    elapsed = time.time() - t0
    report  = {
        "pdf": name, "total_pages": total,
        "pass":  sum(1 for p in page_results.values() if p.quality == "pass"),
        "warn":  sum(1 for p in page_results.values() if p.quality == "warn"),
        "fail":  sum(1 for p in page_results.values() if p.quality == "fail"),
        "agent_usage": {
            "deepseek": sum(1 for p in page_results.values() if p.agent_used == "deepseek"),
            "paddle":   sum(1 for p in page_results.values() if p.agent_used == "paddle"),
            "got":      sum(1 for p in page_results.values() if p.agent_used == "got"),
            "qwen":     sum(1 for p in page_results.values() if p.agent_used == "qwen"),
            "fallback": sum(1 for p in page_results.values() if p.agent_used == "fallback"),
        },
        "elapsed_sec": round(elapsed, 1),
        "output": str(final_path),
    }
    with open(out_dir / "report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    log.info(
        f"完成 {name} | 耗时 {elapsed:.0f}s | "
        f"pass={report['pass']} warn={report['warn']} fail={report['fail']} | "
        f"agent使用: {report['agent_usage']}"
    )
    return str(final_path)


# ═══════════════════════════════════════════════════════════
# 批量入口
# ═══════════════════════════════════════════════════════════
def batch_run(pdf_list: List[str], output_root: str, skip_cached: bool = True):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    succeeded, failed = [], []

    for i, pdf_path in enumerate(pdf_list):
        name      = Path(pdf_path).stem
        final_mmd = output_root / name / f"{name}_final.mmd"

        if skip_cached and final_mmd.exists():
            log.info(f"[{i+1}/{len(pdf_list)}] 跳过（已完成）: {name}")
            succeeded.append(str(pdf_path))
            continue

        log.info(f"[{i+1}/{len(pdf_list)}] 处理: {name}")
        try:
            result = process_pdf(pdf_path, str(output_root), skip_cached)
            succeeded.append(result)
        except Exception as e:
            log.error(f"❌ {name} 失败: {e}", exc_info=True)
            failed.append({"pdf": str(pdf_path), "error": str(e)})

    summary = {
        "total": len(pdf_list),
        "succeeded": len(succeeded),
        "failed": len(failed),
        "failed_list": failed,
    }
    with open(output_root / "batch_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log.info(f"\n批量完成: 成功 {len(succeeded)}/{len(pdf_list)} 失败 {len(failed)}")


if __name__ == "__main__":
    import glob, argparse
    
    # 🌟 核心修复：兼容 FastAPI 单文件接口，自动读取后端传入的 config.py 路径
    try:
        from config import INPUT_PATH, OUTPUT_PATH
    except ImportError:
        INPUT_PATH = OUTPUT_PATH = None

    parser = argparse.ArgumentParser(description="医学 PDF 多 Agent OCR")
    parser.add_argument("--input",    default=INPUT_PATH,  help="PDF 文件或目录")
    parser.add_argument("--output",   default=OUTPUT_PATH,  help="输出根目录")
    parser.add_argument("--no-cache", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    if not args.input or not args.output:
        log.error("未找到输入或输出路径！")
        exit(1)

    inp = Path(args.input)
    pdf_list = sorted(glob.glob(str(inp / "*.pdf"))) if inp.is_dir() else [str(inp)]

    if not pdf_list:
        log.error(f"未找到 PDF 文件: {inp}")
        exit(1)

    log.info(f"共找到 {len(pdf_list)} 份 PDF")
    batch_run(pdf_list, args.output, skip_cached=not args.no_cache)