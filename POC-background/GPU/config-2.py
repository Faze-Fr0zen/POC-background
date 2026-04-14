BASE_SIZE = 1024
IMAGE_SIZE = 1024
CROP_MODE = False
MIN_CROPS = 2
MAX_CROPS = 6
MAX_CONCURRENCY = 10
NUM_WORKERS = 32
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = True

MODEL_PATH = r'/root/autodl-tmp/deepseek-ocr-http/deepseek-ocr'
INPUT_PATH = r'/root/autodl-tmp/deepseek-ocr-http/workspace/uploads/《运动营养学》_20260409_012750_7040eebd.pdf'
OUTPUT_PATH = r'/root/autodl-tmp/deepseek-ocr-http/workspace/results/ocr_task_ad685acf_20260409_012809_200a48ad'
PROMPT = """<image>
"""

from transformers import AutoTokenizer
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)