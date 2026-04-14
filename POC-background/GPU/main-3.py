# GPU 服务：负责 OCR、Markdown 切分、向量化
# 对外提供：提交 OCR、获取 OCR Markdown、切分、向量化、一体化向量化接口

import asyncio, functools, hashlib, importlib.util, os, re, uuid
from pathlib import Path
from typing import Any
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from file_manager import save_uploaded_file
from config_loader import RESULTS_DIR
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
import transformers.utils.import_utils

# 兼容 FlagEmbedding 与 transformers 的版本差异
if not hasattr(transformers.utils.import_utils, 'is_torch_fx_available'):
    transformers.utils.import_utils.is_torch_fx_available = lambda: False

from FlagEmbedding import BGEM3FlagModel

# 兼容两种 runner 文件名
try:
    from inference_runner import run_ocr_task, read_task_state
except ImportError:
    p = Path(__file__).with_name('inference_runner-2.py')
    s = importlib.util.spec_from_file_location('runner2', p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    run_ocr_task, read_task_state = m.run_ocr_task, m.read_task_state

app = FastAPI(title='GPU OCR Vector Service', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

# websocket 连接表：用于推送 OCR 进度
active_connections = {}
# 启动时加载的模型
embedding_model = None
md_tokenizer = None
BGE_MODEL_PATH = os.getenv('BGE_MODEL_PATH', '/root/autodl-tmp/models/bge-m3')


# ===== 请求体 =====
class ChunkRequest(BaseModel):
    # 提交修订后的 markdown 进行切分
    doc_name: str
    md_text: str


class EmbedRequest(BaseModel):
    # 对已切好的父子块做向量化
    doc_name: str
    chunks: list[dict[str, Any]]


# ===== 基础工具 =====
def h(text: str) -> str:
    """生成短哈希，用作 doc_id / section_id。"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:16]


def evidence(text: str) -> str:
    """根据关键词估算医学证据等级。"""
    text = text.lower()
    if re.search(r'(指南|guideline|实践规范)', text): return '临床指南 (Level I)'
    if re.search(r'(meta分析|meta-analysis|系统评价|systematic review)', text): return 'Meta分析/系统评价 (Level I)'
    if re.search(r'(随机对照|rct|randomized controlled)', text): return 'RCT研究 (Level II)'
    if re.search(r'(队列研究|cohort)', text): return '队列研究 (Level III)'
    if re.search(r'(病例对照|case-control)', text): return '病例对照研究 (Level IV)'
    if re.search(r'(专家共识|consensus|专家建议)', text): return '专家共识 (Level V)'
    if re.search(r'(病例报告|case report|个案)', text): return '病例报告 (Level VI)'
    return '常规医学文献'


def prune(weights, max_tokens=32):
    """裁剪 sparse 向量，减小响应和入库体积。"""
    if not weights: return {}
    items = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    keep = min(max_tokens, max(15, len(items) // 2))
    return {str(k): float(v) for k, v in items[:keep] if v > 0.05}


def normalize(text: str) -> str:
    """把 OCR 文本里的常见标题模式转成 markdown 标题。"""
    out = []
    for line in text.split('\n'):
        s = line.strip(); c = re.sub(r'^[#\s]+', '', s)
        if not s or len(s) >= 80:
            out.append(line); continue
        if re.match(r'^(第[一二三四五六七八九十百]+[章部分]|[一二三四五六七八九十百]+、)', c):
            line = '# ' + c
        elif re.match(r'^(第[一二三四五六七八九十百]+节|[（\(][一二三四五六七八九十百]+[）\)])', c):
            line = '## ' + c
        elif '专家共识' in c and len(c) < 30:
            line = '## ' + c
        out.append(line)
    return '\n'.join(out)


def page_offsets(text: str):
    """识别分页标记，建立字符位置到页码的映射。"""
    pages = re.split(r'<\s*-{3}\s*Page\s*Split\s*-{3}\s*>', text, flags=re.I)
    if len(pages) == 1: return text, [(1, 0, len(text))]
    rebuilt, offsets, cur = '', [], 0
    for i, page in enumerate(pages):
        rebuilt += page
        offsets.append((i + 1, cur, cur + len(page)))
        cur += len(page)
    return rebuilt, offsets


def page_of(offsets, index: int) -> int:
    for p, s, e in offsets:
        if s <= index < e: return p
    return offsets[-1][0]


def split_headers(text: str):
    """按 markdown 标题拆分大段，并保留上下文路径。"""
    ms = list(re.finditer(r'^(#{1,2})\s+(.*)', text, re.M))
    hs = list(re.finditer(r'^(#{1,3})\s+(.*)', text, re.M))
    if not ms: return [{'path': '引言/摘要', 'start': 0, 'text': text}]
    out, h1, h2, h3 = [], '', '', ''
    if ms[0].start() > 0:
        out.append({'path': '引言/摘要', 'start': 0, 'text': text[:ms[0].start()]})
    for i, m in enumerate(ms):
        start = m.start(); end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        for x in hs:
            if x.start() > start: break
            lv, title = len(x.group(1)), x.group(2).strip()
            if lv == 1: h1, h2, h3 = title, '', ''
            elif lv == 2: h2, h3 = title, ''
            else: h3 = title
        out.append({'path': ' > '.join([x for x in [h1, h2, h3] if x]) or '正文', 'start': start, 'text': text[start:end].strip()})
    return out


def chunk_md(doc_name: str, md_text: str):
    """把 markdown 切分为父块/子块结构。"""
    if md_tokenizer is None: raise RuntimeError('tokenizer 未加载')
    text, offsets = page_offsets(normalize(md_text))
    doc_id, ev = h(doc_name), evidence(doc_name + '\n' + text[:2000])
    parent_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(md_tokenizer, chunk_size=800, chunk_overlap=120)
    child_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(md_tokenizer, chunk_size=320, chunk_overlap=60)
    out = []
    for raw in split_headers(text):
        base = raw['text'].strip()
        if not base: continue
        if len(base) < 200 and re.search(r'(doi:|参考文献|references|email:|通信作者|收稿日期)', base, re.I): continue
        parent_parts, cur = parent_splitter.split_text(base), 0
        for i, parent_text in enumerate(parent_parts):
            parent_text = parent_text.strip()
            if len(parent_text) < 100: continue
            rel = base.find(parent_text, cur); rel = cur if rel == -1 else rel; cur = rel + len(parent_text)
            global_start = raw['start'] + rel
            context_path = raw['path'] + (f' (Part {i + 1})' if len(parent_parts) > 1 else '')
            parent_id, section_id = str(uuid.uuid4()), h(context_path)
            parent = {'parent_id': parent_id, 'metadata': {'doc_id': doc_id, 'section_id': section_id, 'doc_name': doc_name, 'page_start': page_of(offsets, global_start), 'page_end': page_of(offsets, global_start + len(parent_text) - 1), 'context_path': context_path, 'publish_date': '2026-04-11', 'evidence_level': ev}, 'text': parent_text}
            child_cur = 0
            for child_text in child_splitter.split_text(parent_text):
                child_text = child_text.strip()
                if len(child_text) < 15 or child_text.count('|') > 8: continue
                if re.search(r'(doi:|参考文献|references|email:|通信作者|收稿日期)', child_text, re.I): continue
                child_rel = parent_text.find(child_text, child_cur); child_rel = child_cur if child_rel == -1 else child_rel; child_cur = child_rel + len(child_text)
                child = {'child_id': str(uuid.uuid4()), 'parent_id': parent_id, 'metadata': {'doc_id': doc_id, 'section_id': section_id, 'doc_name': doc_name, 'page_num': page_of(offsets, global_start + child_rel), 'evidence_level': ev, 'context_path': context_path}, 'text': child_text}
                out.append({'parent': parent, 'child': child})
    return out


def embed_chunks(doc_name: str, chunks: list[dict[str, Any]]):
    """为父块补充 dense 向量，为子块补充 dense+sparse 向量。"""
    if embedding_model is None: raise RuntimeError('向量模型未加载')
    parents, order, children = {}, [], []
    for item in chunks:
        parent, child = dict(item['parent']), dict(item['child'])
        pid = parent['parent_id']
        if pid not in parents:
            parents[pid] = parent; order.append(pid)
        children.append(child)
    parent_texts = [parents[pid]['text'] for pid in order]
    if parent_texts:
        parent_vecs = embedding_model.encode(parent_texts, return_dense=True, return_sparse=False)['dense_vecs'].tolist()
        for i, pid in enumerate(order): parents[pid]['dense_vector'] = [float(v) for v in parent_vecs[i]]
    child_vecs = embedding_model.encode([c['text'] for c in children], return_dense=True, return_sparse=True)
    out = []
    for i, item in enumerate(chunks):
        child = dict(item['child'])
        child['dense_vector'] = [float(v) for v in child_vecs['dense_vecs'][i]]
        child['sparse_vector'] = prune(child_vecs['lexical_weights'][i])
        out.append({'doc_name': doc_name, 'parent': parents[item['parent']['parent_id']], 'child': child})
    return out


def get_md(task_id: str):
    """根据 OCR 任务 ID 找到 OCR 结果中的 markdown 文件。"""
    state = read_task_state(task_id)
    if not state: raise HTTPException(404, '任务不存在')
    if state.get('status') == 'running': raise HTTPException(409, 'OCR 任务仍在执行中')
    if state.get('status') == 'error': raise HTTPException(500, state.get('message', 'OCR 任务失败'))
    result_dir = Path(state['result_dir'])
    files = [p for p in result_dir.glob('*.mmd') if '_det' not in p.name] or [p for p in result_dir.glob('*.md') if '_det' not in p.name]
    if not files: raise HTTPException(404, '未找到 OCR 输出的 Markdown 文件')
    return files[0], state.get('filename') or files[0].stem


async def push_progress(ws: WebSocket, task_id: str, progress: int):
    """通过 websocket 推送 OCR 进度。"""
    try:
        await ws.send_json({'task_id': task_id, 'progress': progress})
    except Exception:
        pass


@app.on_event('startup')
def load_model():
    """服务启动时加载 BGE-M3 模型。"""
    global embedding_model, md_tokenizer
    embedding_model = BGEM3FlagModel(BGE_MODEL_PATH, use_fp16=True, device='cuda')
    md_tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_PATH, local_files_only=True)


# ===== 对外接口 =====
@app.post('/api/ocr/tasks')
async def ocr_submit(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """上传文件并异步启动 OCR。"""
    file_path, file_type = save_uploaded_file(file)
    task_id = str(uuid.uuid4())[:8]
    async def bg():
        loop = asyncio.get_running_loop()
        def cb(p: int):
            if task_id in active_connections:
                asyncio.run_coroutine_threadsafe(push_progress(active_connections[task_id], task_id, p), loop)
        fn = functools.partial(run_ocr_task, input_path=file_path, task_id=task_id, on_progress=cb, prompt='<image>\n')
        result = await loop.run_in_executor(None, fn)
        if task_id in active_connections: await active_connections[task_id].send_json(result)
    background_tasks.add_task(bg)
    return {'status': 'running', 'task_id': task_id, 'file_path': file_path, 'file_type': file_type}


@app.get('/api/ocr/tasks/{task_id}/markdown')
async def ocr_markdown(task_id: str):
    """读取 OCR 输出的 mmd/md 文本。"""
    md, doc_name = get_md(task_id)
    return {'status': 'success', 'task_id': task_id, 'doc_name': doc_name, 'md_path': str(md), 'md_text': md.read_text(encoding='utf-8', errors='replace')}


@app.post('/api/chunk/tasks')
async def chunk_submit(payload: ChunkRequest):
    """将修订后的 markdown 提交给切分服务。"""
    chunks = chunk_md(payload.doc_name, payload.md_text)
    return {'status': 'success', 'doc_name': payload.doc_name, 'chunk_count': len(chunks), 'chunks': chunks}


@app.post('/api/embed/tasks')
async def embed_submit(payload: EmbedRequest):
    """将切分结果提交给向量模型。"""
    chunks = embed_chunks(payload.doc_name, payload.chunks)
    return {'status': 'success', 'doc_name': payload.doc_name, 'chunk_count': len(chunks), 'chunks': chunks}


@app.post('/api/vectorize/result')
async def vectorize_result(task_id: str):
    """按 task_id 直接完成 markdown 读取、切分、向量化。"""
    md, doc_name = get_md(task_id)
    text = md.read_text(encoding='utf-8', errors='replace')
    chunks = chunk_md(doc_name, text)
    return {'status': 'success', 'task_id': task_id, 'doc_name': doc_name, 'full_text': text, 'chunks': embed_chunks(doc_name, chunks)}


@app.websocket('/ws/progress/{task_id}')
async def ws_progress(websocket: WebSocket, task_id: str):
    """OCR 进度 websocket。"""
    await websocket.accept(); active_connections[task_id] = websocket
    try:
        while True: await asyncio.sleep(1)
    except WebSocketDisconnect:
        active_connections.pop(task_id, None)


@app.get('/api/progress/{task_id}')
async def progress(task_id: str):
    """HTTP 方式查询 OCR 进度。"""
    state = read_task_state(task_id)
    if not state: return {'status': 'error'}
    return {'status': 'success', 'task_id': task_id, 'state': state.get('status'), 'progress': state.get('progress', 0)}


@app.get('/api/health')
def health():
    """健康检查。"""
    return {'status': 'ok', 'embedding_ready': embedding_model is not None, 'results_dir': str(RESULTS_DIR)}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=6006)
