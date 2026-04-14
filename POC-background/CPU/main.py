# CPU 服务：负责向量入库、向量检索，并调用 GPU 服务生成向量

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility, RRFRanker
from typing import Any
import requests
import os

# ===== 基础配置 =====
MILVUS_HOST = os.getenv('MILVUS_HOST', 'localhost')
MILVUS_PORT = os.getenv('MILVUS_PORT', '19530')
GPU_BASE_URL = os.getenv('GPU_BASE_URL', 'http://127.0.0.1:6006')
DENSE_DIM = int(os.getenv('DENSE_DIM', '1024'))
PARENT_COLL = 'parent_section'
CHILD_COLL = 'child_section'

app = FastAPI(title='CPU Vector Store Service', version='1.0.0')
# 允许前端或其他服务跨域调用
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

# Milvus 集合对象，启动时初始化
parent_coll = None
child_coll = None


# ===== 请求体 =====
class StoreByTaskRequest(BaseModel):
    # 根据 OCR 任务 ID，调用 GPU 接口完成切分+向量化后再入库
    task_id: str


class StoreByChunksRequest(BaseModel):
    # 直接接收已向量化的父子块并写入 Milvus
    doc_name: str
    chunks: list[dict[str, Any]]


class SearchRequest(BaseModel):
    # 检索请求，接口固定返回 top5
    question: str


# ===== Milvus 初始化 =====
def connect_milvus():
    """建立到 Milvus 的连接。"""
    connections.connect(alias='default', host=MILVUS_HOST, port=MILVUS_PORT)


def init_collections():
    """如果集合不存在则创建；存在则直接加载。"""
    global parent_coll, child_coll

    if not utility.has_collection(PARENT_COLL):
        parent_fields = [
            FieldSchema(name='parent_id', dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(name='doc_id', dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name='section_id', dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name='doc_name', dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name='page_start', dtype=DataType.INT64),
            FieldSchema(name='page_end', dtype=DataType.INT64),
            FieldSchema(name='context_path', dtype=DataType.VARCHAR, max_length=1000),
            FieldSchema(name='publish_date', dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name='evidence_level', dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name='text', dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name='dense_vector', dtype=DataType.FLOAT_VECTOR, dim=DENSE_DIM),
        ]
        parent_coll = Collection(PARENT_COLL, schema=CollectionSchema(fields=parent_fields))
        parent_coll.create_index('dense_vector', {'index_type': 'IVF_FLAT', 'metric_type': 'COSINE', 'params': {'nlist': 1024}})
    else:
        parent_coll = Collection(PARENT_COLL)

    if not utility.has_collection(CHILD_COLL):
        child_fields = [
            FieldSchema(name='child_id', dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(name='parent_id', dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name='metadata', dtype=DataType.JSON),
            FieldSchema(name='text', dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name='dense_vector', dtype=DataType.FLOAT_VECTOR, dim=DENSE_DIM),
            FieldSchema(name='sparse_vector', dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]
        child_coll = Collection(CHILD_COLL, schema=CollectionSchema(fields=child_fields))
        child_coll.create_index('dense_vector', {'index_type': 'IVF_FLAT', 'metric_type': 'COSINE', 'params': {'nlist': 1024}})
        child_coll.create_index('sparse_vector', {'index_type': 'SPARSE_INVERTED_INDEX', 'metric_type': 'IP'})
    else:
        child_coll = Collection(CHILD_COLL)

    parent_coll.load()
    child_coll.load()


def ensure_ready():
    """确保 Milvus 连接与集合已完成初始化。"""
    global parent_coll, child_coll
    if parent_coll is None or child_coll is None:
        connect_milvus()
        init_collections()


# ===== GPU 服务调用 =====
def gpu_post(path: str, **kwargs):
    """转发 POST 请求到 GPU 服务。"""
    r = requests.post(f'{GPU_BASE_URL}{path}', timeout=600, **kwargs)
    if r.status_code >= 400:
        try:
            detail = r.json()
        except Exception:
            detail = r.text
        raise HTTPException(status_code=r.status_code, detail=detail)
    return r.json()


def gpu_get(path: str, **kwargs):
    """转发 GET 请求到 GPU 服务。"""
    r = requests.get(f'{GPU_BASE_URL}{path}', timeout=600, **kwargs)
    if r.status_code >= 400:
        try:
            detail = r.json()
        except Exception:
            detail = r.text
        raise HTTPException(status_code=r.status_code, detail=detail)
    return r.json()


# ===== 入库与检索 =====
def dedupe_parents(chunks: list[dict[str, Any]]):
    """同一 parent 可能对应多个 child，入库前先去重父块。"""
    seen = {}
    rows = []
    for item in chunks:
        p = item['parent']
        pid = p['parent_id']
        if pid in seen:
            continue
        seen[pid] = True
        rows.append(p)
    return rows


def insert_chunks(doc_name: str, chunks: list[dict[str, Any]]):
    """把已向量化的父子块写入 Milvus。"""
    ensure_ready()
    parents = dedupe_parents(chunks)

    if parents:
        parent_data = [
            [p['parent_id'] for p in parents],
            [p['metadata']['doc_id'] for p in parents],
            [p['metadata']['section_id'] for p in parents],
            [p['metadata']['doc_name'] for p in parents],
            [p['metadata']['page_start'] for p in parents],
            [p['metadata']['page_end'] for p in parents],
            [p['metadata']['context_path'] for p in parents],
            [p['metadata']['publish_date'] for p in parents],
            [p['metadata']['evidence_level'] for p in parents],
            [p['text'] for p in parents],
            [p['dense_vector'] for p in parents],
        ]
        parent_coll.insert(parent_data)

    children = [item['child'] for item in chunks]
    if children:
        child_data = [
            [c['child_id'] for c in children],
            [c['parent_id'] for c in children],
            [c['metadata'] for c in children],
            [c['text'] for c in children],
            [c['dense_vector'] for c in children],
            [c['sparse_vector'] for c in children],
        ]
        child_coll.insert(child_data)

    parent_coll.flush()
    child_coll.flush()
    return {'status': 'success', 'doc_name': doc_name, 'parent_count': len(parents), 'child_count': len(children)}


def search(question: str):
    """检索时固定返回 top5，并返回命中子块 metadata。"""
    ensure_ready()

    query = gpu_post(
        '/api/embed/tasks',
        json={
            'doc_name': 'query',
            'chunks': [{
                'parent': {
                    'parent_id': 'query-parent',
                    'metadata': {
                        'doc_id': 'query',
                        'section_id': 'query',
                        'doc_name': 'query',
                        'page_start': 1,
                        'page_end': 1,
                        'context_path': 'query',
                        'publish_date': '',
                        'evidence_level': 'query',
                    },
                    'text': question,
                },
                'child': {
                    'child_id': 'query-child',
                    'parent_id': 'query-parent',
                    'metadata': {
                        'doc_id': 'query',
                        'section_id': 'query',
                        'doc_name': 'query',
                        'page_num': 1,
                        'evidence_level': 'query',
                        'context_path': 'query',
                    },
                    'text': question,
                },
            }],
        },
    )

    qchild = query['chunks'][0]['child']
    res = child_coll.hybrid_search(
        [qchild['dense_vector']],
        [qchild['sparse_vector']],
        anns_fields=['dense_vector', 'sparse_vector'],
        params=[
            {'metric_type': 'COSINE', 'params': {'nprobe': 10}},
            {'metric_type': 'IP', 'params': {}},
        ],
        limit=5,
        rerank=RRFRanker(),
        output_fields=['child_id', 'parent_id', 'text', 'metadata'],
    )

    out = []
    for hits in res:
        for hit in hits:
            pid = hit.entity.get('parent_id')
            parent_rows = parent_coll.query(
                expr=f"parent_id == '{pid}'",
                output_fields=['doc_name', 'context_path', 'text', 'publish_date', 'evidence_level'],
            )
            parent_info = parent_rows[0] if parent_rows else {}
            out.append({
                'score': round(hit.score, 4),
                'child_id': hit.entity.get('child_id'),
                'child_text': hit.entity.get('text'),
                'metadata': hit.entity.get('metadata'),
                'doc_name': parent_info.get('doc_name'),
                'parent_text': parent_info.get('text'),
                'context_path': parent_info.get('context_path'),
                'publish_date': parent_info.get('publish_date'),
                'evidence_level': parent_info.get('evidence_level'),
            })
    return out


@app.on_event('startup')
def startup():
    # 服务启动时先把 Milvus 连接和集合准备好
    ensure_ready()


# ===== 对外接口 =====
@app.get('/api/health')
def health():
    """健康检查。"""
    ensure_ready()
    return {'status': 'ok', 'milvus_host': MILVUS_HOST, 'milvus_port': MILVUS_PORT, 'gpu_base_url': GPU_BASE_URL}


@app.get('/api/ocr/tasks/{task_id}/markdown')
def get_markdown(task_id: str):
    """透传 GPU 服务的 OCR Markdown 获取接口。"""
    return gpu_get(f'/api/ocr/tasks/{task_id}/markdown')


@app.post('/api/vector/store/task')
def store_by_task(payload: StoreByTaskRequest):
    """按 OCR 任务 ID 直接调用 GPU 一体化向量接口并写入 Milvus。"""
    data = gpu_post('/api/vectorize/result', params={'task_id': payload.task_id})
    return insert_chunks(data['doc_name'], data['chunks'])


@app.post('/api/vector/store/chunks')
def store_by_chunks(payload: StoreByChunksRequest):
    """直接接收已向量化的块数据并入库。"""
    return insert_chunks(payload.doc_name, payload.chunks)


@app.post('/api/vector/search')
def vector_search(payload: SearchRequest):
    """执行混合检索，固定返回 top5 结果，并附带元数据。"""
    return {'status': 'success', 'question': payload.question, 'top_k': 5, 'items': search(payload.question)}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=7001)
