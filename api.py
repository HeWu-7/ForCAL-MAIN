import os
import cv2
import uuid
import torch
import shutil
import argparse
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from torch_kmeans import KMeans
from torch_kmeans.utils.distances import CosineSimilarity

# --- 1. 基础配置与参数解析 ---
parser = argparse.ArgumentParser()
parser.add_argument('--input_size', type=int, default=1024)
parser.add_argument('--gt_ratio', type=int, default=16)
parser.add_argument('--metric', type=str, default='cosine')
# 使用 parse_known_args 避免与 uvicorn 的命令行参数冲突
args, unknown = parser.parse_known_args()

DEVICE = torch.device('cpu')
os.makedirs("demo/input", exist_ok=True)
os.makedirs("demo/output", exist_ok=True)

# --- 2. 模型结构定义 (根据你提供的 vit.py/hrnet.py 逻辑简化) ---
# 注意：这里假设你已经有现成的 models.vit 和 models.hrnet
try:
    from models.vit import FOCAL_ViT
    from models.hrnet import FOCAL_HRNet
except ImportError:
    print("Error: 请确保 models 文件夹及 vit.py/hrnet.py 在当前目录下。")


class FOCAL(nn.Module):
    def __init__(self, net_list=[('ViT', '')]):
        super(FOCAL, self).__init__()
        self.network_list = nn.ModuleList()
        for net_name, net_weight in net_list:
            if net_name == 'HRNet':
                cur_net = FOCAL_HRNet()
            else:
                cur_net = FOCAL_ViT()

            if net_weight != '':
                self.load(cur_net, net_weight)
            self.network_list.append(cur_net.to(DEVICE))

        self.clustering = KMeans(verbose=False, n_clusters=2, distance=CosineSimilarity, device=DEVICE)

    def process(self, Ii, isTrain=False):
        with torch.no_grad():
            Fo = self.network_list[0](Ii)
            Fo = Fo.permute(0, 2, 3, 1)
            B, H, W, C = Fo.shape
            Fo = F.normalize(Fo, dim=3)

            if len(self.network_list) > 1:
                Fo_list = [Fo]
                for additional_net in self.network_list[1:]:
                    Fo_add = additional_net(Ii)
                    Fo_add = F.interpolate(Fo_add, (H, W))
                    Fo_add = Fo_add.permute(0, 2, 3, 1)
                    Fo_add = F.normalize(Fo_add, dim=3)
                    Fo_list.append(Fo_add)
                Fo = torch.cat(Fo_list, dim=3)

            Fo_flat = torch.flatten(Fo, start_dim=1, end_dim=2)
            result = self.clustering(x=Fo_flat, k=2)
            Lo_batch = result.labels

            Mo = None
            for idx in range(B):
                Lo = Lo_batch[idx]
                if torch.sum(Lo) > torch.sum(1 - Lo):
                    Lo = 1 - Lo
                Lo = Lo.view(H, W)[None, :, :, None]
                Mo = torch.cat([Mo, Lo], dim=0) if Mo is not None else Lo
            return Mo.permute(0, 3, 1, 2).float()

    def load(self, extractor, path=''):
        weight_path = os.path.join('weights', path)
        state_dict = torch.load(weight_path, map_location=DEVICE)
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        extractor.load_state_dict(new_state_dict, strict=False)


# --- 3. 初始化 FastAPI 与模型 ---
app = FastAPI()

# 静态目录挂载：前端访问 http://ip:8000/static_output/xxx.png
app.mount("/static_output", StaticFiles(directory="demo/output"), name="output")

# 全局模型实例
MODEL = FOCAL(net_list=[('ViT', 'FOCAL_ViT_weights.pth')])
MODEL.eval()


def check_if_fake(mask_np, threshold=0.001):
    """判定逻辑：白色像素占比"""
    white_pixels = np.sum(mask_np == 255)
    total_pixels = mask_np.size
    ratio = white_pixels / total_pixels
    return bool(ratio > threshold), ratio


# --- 4. API 路由 ---
@app.get("/")
def home():
    return {"message": "FOCAL Forgery Detection API is running"}


@app.post("/detect")
async def detect_api(file: UploadFile = File(...)):
    # 生成唯一ID
    file_id = str(uuid.uuid4())[:8]

    # 读取图片数据
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return {"error": "Invalid image file"}

    H, W, _ = img.shape

    # 预处理
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (args.input_size, args.input_size)).astype('float32') / 255.
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    # 模型推理
    with torch.no_grad():
        mask_out = MODEL.process(img_tensor, isTrain=False)
        mask_np = mask_out.squeeze().cpu().numpy() * 255.
        mask_np = cv2.resize(mask_np, (W, H))  # 还原原图尺寸
        mask_np = (mask_np > 127).astype(np.uint8) * 255

        # 保存结果
    mask_filename = f"{file_id}_mask.png"
    mask_path = os.path.join("demo/output", mask_filename)
    cv2.imwrite(mask_path, mask_np)

    # 异常判定
    is_fake, ratio = check_if_fake(mask_np)

    return {
        "status": "success",
        "is_fake": is_fake,
        "label": "Fake" if is_fake else "Real",
        "fake_pixel_ratio": round(float(ratio), 5),
        "mask_url": f"/static_output/{mask_filename}",
        "message": "检测到篡改区域" if is_fake else "未发现明显篡改"
    }


if __name__ == "__main__":
    import uvicorn

    # 启动命令
    uvicorn.run(app, host="127.0.0.0", port=8001)