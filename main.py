import os
import cv2
import time
import shutil
import random
import datetime
import argparse
import numpy as np
import logging as logger
import albumentations as A
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_kmeans import KMeans
from torch_kmeans.utils.distances import CosineSimilarity
from sklearn.metrics import f1_score

# 假设这些本地库文件存在
try:
    from losses import MyInfoNCE
    from models.vit import FOCAL_ViT
    from models.hrnet import FOCAL_HRNet
except ImportError:
    print("请确保 losses.py, models/vit.py, models/hrnet.py 在当前目录下。")

logger.basicConfig(level=logger.INFO,
                   format='%(levelname)s %(asctime)s] %(message)s',
                   datefmt='%m-%d %H:%M:%S')

parser = argparse.ArgumentParser()
parser.add_argument('--type', type=str, default='test_single', help='one of [train, val, test_single, flist]')
parser.add_argument('--input_size', type=int, default=1024, help='size of resized input')
parser.add_argument('--gt_ratio', type=int, default=16, help='resolution of input / output, 4 for HRNet and 16 for ViT')
parser.add_argument('--train_bs', type=int, default=4, help='training batch size')
parser.add_argument('--test_bs', type=int, default=1, help='testing batch size (CPU建议设为1)')
parser.add_argument('--save_res', type=int, default=1, help='whether to save the output')
parser.add_argument('--gpu', type=str, default='', help='CPU版本忽略此参数')
parser.add_argument('--metric', type=str, default='cosine', help='metric for loss and clustering')
parser.add_argument('--path_input', type=str, default='demo/input/', help='path of input forgeries')
parser.add_argument('--path_gt', type=str, default='demo/gt/', help='path of ground-truth')
parser.add_argument('--nickname', type=str, default='demo', help='short name for the dataset')
parser.add_argument('--img', type=str, default=None, help='path to single image')

args = parser.parse_args()

# 强制指定设备为 CPU
device = torch.device('cpu')


def rm_and_make_dir(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)


def thresholding(x, thres=0.5):
    x[x <= int(thres * 255)] = 0
    x[x > int(thres * 255)] = 255
    return x


def convert(x):
    x = x * 255.
    return x.permute(0, 2, 3, 1).cpu().detach().numpy()


def metric_iou(prediction, groundtruth):
    intersection = np.logical_and(prediction, groundtruth)
    union = np.logical_or(prediction, groundtruth)
    iou = np.sum(intersection) / (np.sum(union) + 1e-6)
    if np.sum(intersection) + np.sum(union) == 0:
        iou = 1
    return iou


class MyDataset(Dataset):
    def __init__(self, num=0, file='', choice='train'):
        self.num = num
        self.choice = choice
        self.filelist = file
        self.transform = transforms.Compose([np.float32, transforms.ToTensor()])
        self.size = args.input_size

    def __getitem__(self, idx):
        fname1, fname2 = self.filelist[idx]
        img = cv2.imread(fname1)[..., ::-1]
        H, W, _ = img.shape
        # 如果没有GT，则生成黑图
        mask = cv2.imread(fname2) if (fname2 and os.path.exists(fname2)) else np.zeros([H, W, 3])
        mask = thresholding(mask)

        img = cv2.resize(img, (self.size, self.size))
        mask = cv2.resize(mask, (self.size // args.gt_ratio, self.size // args.gt_ratio))
        mask = thresholding(mask)

        img = img.astype('float') / 255.
        mask = mask.astype('float') / 255.
        return self.transform(img), torch.from_numpy(mask[:, :, :1]).float().permute(2, 0, 1), H, W, fname1.split('/')[
            -1]

    def __len__(self):
        return self.num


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

            self.network_list.append(cur_net.to(device))

        self.clustering = KMeans(verbose=False, n_clusters=2, distance=CosineSimilarity, device=device)

    def process(self, Ii, Mg=None, isTrain=False):
        # CPU 版本仅保留测试逻辑 (isTrain=False)
        with torch.no_grad():
            # 获取主网络特征
            Fo = self.network_list[0](Ii)
            Fo = Fo.permute(0, 2, 3, 1)
            B, H, W, C = Fo.shape
            Fo = F.normalize(Fo, dim=3)

            # 如果有多个网络模型做融合
            if len(self.network_list) > 1:
                Fo_list = [Fo]
                for additional_net in self.network_list[1:]:
                    Fo_add = additional_net(Ii)
                    Fo_add = F.interpolate(Fo_add, (H, W))
                    Fo_add = Fo_add.permute(0, 2, 3, 1)
                    Fo_add = F.normalize(Fo_add, dim=3)
                    Fo_list.append(Fo_add)
                Fo = torch.cat(Fo_list, dim=3)

            # 聚类生成 Mask
            Mo = None
            Fo_flat = torch.flatten(Fo, start_dim=1, end_dim=2)
            result = self.clustering(x=Fo_flat, k=2)
            Lo_batch = result.labels

            for idx in range(B):
                Lo = Lo_batch[idx]
                # 简单背景假设：样本点少的通常是篡改区域
                if torch.sum(Lo) > torch.sum(1 - Lo):
                    Lo = 1 - Lo
                Lo = Lo.view(H, W)[None, :, :, None]
                Mo = torch.cat([Mo, Lo], dim=0) if Mo is not None else Lo

            return Mo.permute(0, 3, 1, 2).float()

    def load(self, extractor, path=''):
        weight_path = os.path.join('weights', path)
        if not os.path.exists(weight_path):
            logger.warning(f"权重文件不存在: {weight_path}")
            return

        # 核心修改：map_location='cpu'
        state_dict = torch.load(weight_path, map_location=device)
        new_state_dict = {}
        for k, v in state_dict.items():
            # 自动移除 DataParallel 的 module. 前缀
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        extractor.load_state_dict(new_state_dict, strict=False)
        logger.info(f'成功从 {path} 加载模型参数 (CPU模式)')


def generate_flist(path_input, path_gt, nickname):
    res = []
    if not os.path.exists('flist'): os.makedirs('flist')
    flist = sorted(os.listdir(path_input))
    for file in flist:
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')):
            img_path = os.path.join(path_input, file)
            name = file.rsplit('.', 1)[0]
            # 尝试寻找对应的 mask
            mask_path = os.path.join(path_gt, name + '.png')
            if not os.path.exists(mask_path): mask_path = ''
            res.append((img_path, mask_path))

    save_path = f'flist/{nickname}_{len(res)}.npy'
    np.save(save_path, np.array(res))
    return save_path


def ForensicTesting(model, bs=1, test_npy=''):
    test_file = np.load(test_npy)
    test_dataset = MyDataset(len(test_file), test_file, choice='test')
    test_loader = DataLoader(dataset=test_dataset, batch_size=bs, num_workers=0, shuffle=False)

    model.eval()
    path_out = 'demo/output/'
    # 修改后：如果文件夹不存在则创建，存在则保留里面的文件
    if not os.path.exists(path_out):
        os.makedirs(path_out)

    logger.info(f"开始推理，共 {len(test_file)} 张图片...")
    for items in test_loader:
        Ii, Mg, Hg, Wg = items[:-1]
        filenames = items[-1]

        # 推理
        Mo = model.process(Ii, isTrain=False)

        # 结果转换
        Mg_np = convert(Mg)
        Mo_np = convert(Mo)

        for i in range(Mo_np.shape[0]):
            h, w = Hg[i].item(), Wg[i].item()
            res = cv2.resize(Mo_np[i], (w, h))
            res = thresholding(res)
            save_name = os.path.join(path_out, filenames[i].rsplit('.', 1)[0] + '_mask.png')
            cv2.imwrite(save_name, res.astype(np.uint8))
            logger.info(f"结果已保存至: {save_name}")


if __name__ == '__main__':
    # 强制单图模式或指定目录模式
    if args.type == 'test_single':
        # 1. 初始化模型 (CPU)
        # 注意：请确保 weights 目录下有对应的权重文件
        model = FOCAL(net_list=[
            ('ViT', 'FOCAL_ViT_weights.pth'),
            # 如果你有 HRNet 权重也可以加入融合: ('HRNet', 'FOCAL_HRNet_weights.pth')
        ])

        # 2. 准备数据列表
        if args.img is not None:
            # 处理单张指定图片
            if not os.path.exists(args.img):
                logger.error(f"找不到图片: {args.img}")
                exit()

            tmp_input_dir = 'demo/single_run/'
            rm_and_make_dir(tmp_input_dir)
            shutil.copy(args.img, tmp_input_dir)
            file_npy = generate_flist(tmp_input_dir, '', 'single_image')
        else:
            # 处理默认目录
            file_npy = generate_flist(args.path_input, args.path_gt, args.nickname)

        # 3. 执行测试
        ForensicTesting(model, bs=args.test_bs, test_npy=file_npy)