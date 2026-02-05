import argparse
import torch
import cv2
import numpy as np
from pathlib import Path
from geoseg.models.UNetFormer import UNetFormer  # 导入模型定义
from tools.cfg import py2cfg  # 导入配置文件加载工具

# 将预测的掩码转换为RGB图像
def label2rgb(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [255, 255, 255]
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 0, 0]
    mask_rgb[np.all(mask_convert == 2, axis=0)] = [255, 255, 0]
    mask_rgb[np.all(mask_convert == 3, axis=0)] = [0, 0, 255]
    mask_rgb[np.all(mask_convert == 4, axis=0)] = [159, 129, 183]
    mask_rgb[np.all(mask_convert == 5, axis=0)] = [0, 255, 0]
    mask_rgb[np.all(mask_convert == 6, axis=0)] = [255, 195, 128]
    return mask_rgb

# 解析输入参数
def get_args():
    parser = argparse.ArgumentParser(description="Inference Script for GeoSeg Model")
    parser.add_argument("-i", "--image_path", type=Path, required=True, help="Path to the input image.")
    parser.add_argument("-c", "--config_path", type=Path, required=True, help="Path to the config file.")
    parser.add_argument("-o", "--output_path", type=Path, required=True, help="Path to save the resulting mask.")
    parser.add_argument("--rgb", action='store_true', help="Whether to save RGB mask")
    return parser.parse_args()

def main():
    args = get_args()

    # 加载配置文件
    config = py2cfg(args.config_path)

    # 加载模型
    model = config.get("net")
    model.cuda()
    model.eval()

    # 加载图片并预处理
    img = cv2.imread(str(args.image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (512, 512))  # 假设模型输入尺寸为 512x512，可根据实际需要调整
    img = img.astype(np.float32) / 255.0  # 归一化
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()  # 调整为 (1, C, H, W) 格式

    # 推理
    with torch.no_grad():
        raw_prediction = model(img)
        prediction = torch.nn.functional.softmax(raw_prediction, dim=1)
        predicted_mask = prediction.argmax(dim=1).squeeze(0).cpu().numpy()

    # 保存结果
    output_path = args.output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
    if args.rgb:
        rgb_mask = label2rgb(predicted_mask)
        rgb_mask = cv2.cvtColor(rgb_mask, cv2.COLOR_RGB2BGR)  # 转为BGR用于保存
        cv2.imwrite(str(output_path), rgb_mask)
    else:
        cv2.imwrite(str(output_path), predicted_mask.astype(np.uint8))

    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    main()
