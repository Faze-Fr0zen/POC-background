import os
import time
import requests

BASE_URL = "http://127.0.0.1:6006"
PDF_FOLDER = "/root/autodl-tmp/deepseek-ocr-http/pdf"  

def main():
    if not os.path.exists(PDF_FOLDER):
        print(f"❌ 找不到文件夹: {PDF_FOLDER}")
        return

    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith('.pdf')]
    total_files = len(pdf_files)
    
    print(f"📂 共找到 {total_files} 份 PDF 文件，开始全自动批量解析...")

    for index, pdf_file in enumerate(pdf_files):
        file_path = os.path.join(PDF_FOLDER, pdf_file)
        print(f"\n==================================================")
        print(f"⏳ 正在处理第 {index + 1}/{total_files} 份: {pdf_file}")
        
        # 💥 核心优化：文件已经在服务器上了，直接把绝对路径发给后端，不再调用 /api/upload 浪费硬盘！
        server_file_path = file_path
        print(f"✅ 直接读取本地文件，跳过上传，节省 50% 硬盘空间...")

        start_res = requests.post(f"{BASE_URL}/api/start", json={"file_path": server_file_path}).json()
        
        if start_res.get("status") == "error":
            print(f"❌ 启动任务失败: {start_res}")
            continue
            
        task_id = start_res["task_id"]
        print(f"🚀 任务已启动，Task ID: {task_id}")

        while True:
            try:
                progress_res = requests.get(f"{BASE_URL}/api/progress/{task_id}").json()
                state = progress_res.get("state")
                progress = progress_res.get("progress", 0)
                
                print(f"📈 当前解析进度: {progress}%", end="\r")

                if state == "finished":
                    print(f"\n🎉 {pdf_file} 解析完成！准备下一个。")
                    break
                elif state == "error":
                    print(f"\n❌ {pdf_file} 解析报错跳过！")
                    break
            except Exception as e:
                pass
            
            time.sleep(5)

    print("\n✅ 所有 PDF 已全部批量处理完毕！请去 workspace/results/ 文件夹验收成果！")

if __name__ == "__main__":
    main()
