import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
import os
import uuid
import cv2

from main import FOCAL, generate_flist


def check_if_fake(mask_np, threshold=0.001):
    """
    直接传入 numpy 格式的 mask 进行判断，不需要先存再读，速度更快
    """
    white_pixels = np.sum(mask_np == 255)
    total_pixels = mask_np.size
    ratio = white_pixels / total_pixels
    return bool(ratio > threshold), ratio

app = FastAPI()

# 配置静态资源访问，方便前端查看图片
# 访问地址类似: http://localhost:8000/output/xxx_mask.png
os.makedirs("demo/input", exist_ok=True)
os.makedirs("demo/output", exist_ok=True)
app.mount("/output", StaticFiles(directory="demo/output"), name="output")

# 初始化模型（全局变量，避免重复加载）
# 建议在 startup 事件中加载
focal_model = FOCAL(net_list=[('ViT', 'FOCAL_ViT_weights.pth')])
focal_model.eval()


@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    # 1. 保存上传的图片到 input
    file_id = str(uuid.uuid4())[:8]
    ext = file.filename.split(".")[-1]
    input_filename = f"{file_id}.{ext}"
    input_path = os.path.join("demo/input", input_filename)

    with open(input_path, "wb") as f:
        f.write(await file.read())

    # 2. 调用模型进行推理 (复用你之前的逻辑)
    # 这里为了演示，假设直接调用你修改后的推理函数
    # 注意：为了 API 性能，建议重写一个简化的推理接口，直接处理单图 Tensor

    # 模拟生成 flist 并检测
    file_npy = generate_flist("demo/single_run/", "", "api_task")  # 建议改为固定目录
    # 执行推理（这里需要根据你的 FOCAL 类微调，直接输入图片返回结果）
    # 假设推理完成后生成了: demo/output/{file_id}_mask.png
    mask_filename = f"{file_id}_mask.png"
    mask_path = os.path.join("demo/output", mask_filename)

    # --- 这里插入你的推理逻辑代码 ---
    # 简单示例（调用你之前的函数）：
    # ForensicTesting(focal_model, bs=1, test_npy=file_npy)

    # 3. 判断结果
    is_fake, ratio = check_if_fake(mask_path)

    return {
        "status": "success",
        "result": "Fake" if is_fake else "Real",
        "fake_ratio": f"{ratio:.2%}",
        "original_image": input_filename,
        "mask_url": f"/output/{mask_filename}" if is_fake else None
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)