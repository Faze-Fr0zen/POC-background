# 医疗知识库后端接口说明

本项目当前分为两部分服务：

- `GPU代码/main-3.py`：负责 `OCR`、`Markdown 切分`、`向量化`
- `CPU代码/main.py`：负责 `向量入库`、`向量检索`

---

## 1. 服务划分

### GPU 服务
默认端口：`6006`

职责：
- 提交文件到 OCR 服务
- 获取 OCR 输出的 Markdown
- 将修改后的 Markdown 提交切分服务
- 将切分结果提交向量模型

### CPU 服务
默认端口：`7001`

职责：
- 调用 GPU 接口获取向量化结果
- 向量入库到 Milvus
- 向量检索

---

## 2. GPU 接口

### 2.1 提交 OCR 任务

- **接口**：`POST /api/ocr/tasks`
- **说明**：上传 PDF/图片并异步启动 OCR
- **请求类型**：`multipart/form-data`
- **参数**：
  - `file`：上传文件

**返回示例**

```json
{
  "status": "running",
  "task_id": "8b3c1a2d",
  "file_path": "/xxx/uploads/test.pdf",
  "file_type": "pdf"
}
```

---

### 2.2 获取 OCR 输出的 Markdown

- **接口**：`GET /api/ocr/tasks/{task_id}/markdown`
- **说明**：根据 `task_id` 读取 OCR 输出的 `.mmd` 或 `.md`

**返回示例**

```json
{
  "status": "success",
  "task_id": "8b3c1a2d",
  "doc_name": "test",
  "md_path": "/xxx/results/test.mmd",
  "md_text": "# 标题\n正文内容"
}
```

---

### 2.3 Markdown 切分

- **接口**：`POST /api/chunk/tasks`
- **说明**：将修订后的 Markdown 提交切分服务

**请求体**

```json
{
  "doc_name": "糖尿病指南",
  "md_text": "# 标题\n修正后的 markdown 内容"
}
```

**返回示例**

```json
{
  "status": "success",
  "doc_name": "糖尿病指南",
  "chunk_count": 12,
  "chunks": [
    {
      "parent": {},
      "child": {}
    }
  ]
}
```

---

### 2.4 向量化

- **接口**：`POST /api/embed/tasks`
- **说明**：对切分结果生成向量

**请求体**

```json
{
  "doc_name": "糖尿病指南",
  "chunks": [
    {
      "parent": {},
      "child": {}
    }
  ]
}
```

**返回说明**
- `parent` 增加：`dense_vector`
- `child` 增加：`dense_vector`、`sparse_vector`

---

### 2.5 OCR 结果一键切分并向量化

- **接口**：`POST /api/vectorize/result?task_id=xxx`
- **说明**：按 `task_id` 自动完成：读取 Markdown -> 切分 -> 向量化

**返回示例**

```json
{
  "status": "success",
  "task_id": "8b3c1a2d",
  "doc_name": "test",
  "full_text": "完整 markdown 文本",
  "chunks": [
    {
      "parent": {},
      "child": {}
    }
  ]
}
```

---

### 2.6 查询 OCR 进度

- **接口**：`GET /api/progress/{task_id}`

**返回示例**

```json
{
  "status": "success",
  "task_id": "8b3c1a2d",
  "state": "running",
  "progress": 60
}
```

---

### 2.7 OCR 进度 websocket

- **接口**：`WS /ws/progress/{task_id}`
- **说明**：实时推送 OCR 进度

---

### 2.8 健康检查

- **接口**：`GET /api/health`

---

## 3. CPU 接口

### 3.1 按 task_id 自动入库

- **接口**：`POST /api/vector/store/task`
- **说明**：CPU 调用 GPU 的 `/api/vectorize/result`，拿到向量结果后写入 Milvus

**请求体**

```json
{
  "task_id": "8b3c1a2d"
}
```

**返回示例**

```json
{
  "status": "success",
  "doc_name": "test",
  "parent_count": 5,
  "child_count": 26
}
```

---

### 3.2 直接传入向量结果入库

- **接口**：`POST /api/vector/store/chunks`
- **说明**：直接接收已向量化的父子块并写入 Milvus

**请求体**

```json
{
  "doc_name": "糖尿病指南",
  "chunks": [
    {
      "parent": {
        "parent_id": "p1",
        "metadata": {},
        "text": "父块文本",
        "dense_vector": []
      },
      "child": {
        "child_id": "c1",
        "parent_id": "p1",
        "metadata": {},
        "text": "子块文本",
        "dense_vector": [],
        "sparse_vector": {}
      }
    }
  ]
}
```

---

### 3.3 向量检索

- **接口**：`POST /api/vector/search`
- **说明**：CPU 调用 GPU 生成 query 向量，再在 Milvus 中检索
- **返回条数**：固定返回 `top5`
- **返回内容**：每条结果都会返回命中的 `metadata`

**请求体**

```json
{
  "question": "2型糖尿病患者体重管理应该注意什么？"
}
```

**返回示例**

```json
{
  "status": "success",
  "question": "2型糖尿病患者体重管理应该注意什么？",
  "top_k": 5,
  "items": [
    {
      "score": 0.9123,
      "child_id": "c1",
      "child_text": "建议控制总能量摄入并结合运动干预。",
      "metadata": {
        "doc_id": "xxx",
        "section_id": "xxx",
        "doc_name": "糖尿病指南",
        "page_num": 3,
        "evidence_level": "临床指南 (Level I)",
        "context_path": "正文 > 体重管理"
      },
      "doc_name": "糖尿病指南",
      "parent_text": "体重管理章节父块内容",
      "context_path": "正文 > 体重管理",
      "publish_date": "2026-04-11",
      "evidence_level": "临床指南 (Level I)"
    }
  ]
}
```

---

### 3.4 透传获取 OCR Markdown

- **接口**：`GET /api/ocr/tasks/{task_id}/markdown`
- **说明**：CPU 透传 GPU 的 Markdown 获取接口

---

### 3.5 健康检查

- **接口**：`GET /api/health`

---

## 4. 推荐调用流程

### 方案一：分步调用

1. GPU：`POST /api/ocr/tasks`
2. GPU：`GET /api/ocr/tasks/{task_id}/markdown`
3. 人工修订 Markdown
4. GPU：`POST /api/chunk/tasks`
5. GPU：`POST /api/embed/tasks`
6. CPU：`POST /api/vector/store/chunks`

### 方案二：一体化入库

1. GPU：`POST /api/ocr/tasks`
2. OCR 完成后，CPU：`POST /api/vector/store/task`
3. CPU 自动调用 GPU 向量化接口并写入 Milvus

---

## 5. 关键环境变量

### GPU 服务
- `BGE_MODEL_PATH`：BGE-M3 模型路径

### CPU 服务
- `MILVUS_HOST`：Milvus 地址
- `MILVUS_PORT`：Milvus 端口
- `GPU_BASE_URL`：GPU 服务地址
- `DENSE_DIM`：向量维度，默认 `1024`
