import os
import csv
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import pathlib
import sys
import utils
import argparse


@utils.resolve_paths
def parse_args(args=None, namespace=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Extract frames from videos.")
    parser.add_argument(
        "-i", "--in_dir", type=pathlib.Path, help="input directory"
    )
    parser.add_argument(
        "-o", "--origin_dir", type=pathlib.Path, help="original directory"
    )

    return parser.parse_args(args=args, namespace=namespace)


def get_model(model_path, device='cpu'):
    from imagebind.models import imagebind_model
    # Instantiate model
    model = imagebind_model.imagebind_huge(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model.to(device)

    return model


def get_feature(model, obj_list, modality='text', device='cpu', model_name='imagebind'):
    if model_name == 'imagebind':
        from imagebind.models.imagebind_model import ModalityType
        from imagebind import data
        if modality == 'text':
            key = ModalityType.TEXT
            value = data.load_and_transform_text(obj_list, device)
        elif modality == 'image':
            key = ModalityType.VISION
            value = data.load_and_transform_vision_data(obj_list, device)
        elif modality == 'audio':
            key = ModalityType.AUDIO
            value = data.load_and_transform_audio_data(obj_list, device)
        inputs = {key: value}
        with torch.no_grad():
            embeddings = model(inputs)[key]
    return embeddings


def extract_frames_from_folder(folder_path, origin_dir, model_name, device, batch_size=100):
    total_files = 0
    frames_files = []

    # 遍历子文件夹，检查文件数量
    for subfolder in os.listdir(folder_path):
        subfolder_path = os.path.join(folder_path, subfolder)

        # 跳过非文件夹
        if not os.path.isdir(subfolder_path):
            continue

        # 获取子文件夹中的文件数量
        files_in_subfolder = os.listdir(subfolder_path)
        if len(files_in_subfolder) < 12:
            # 如果子文件夹中的文件数少于12，提取帧
            origin_path = os.path.join(origin_dir, os.path.basename(subfolder_path))
            for frame_path in os.listdir(origin_path):
                full_frame_path = os.path.join(origin_path, frame_path)
                # if os.path.exists(full_frame_path.replace('frames', f'{model_name}/frames').replace('.jpg', '.npy')):
                #     continue
                frames_files.append(full_frame_path)
                total_files += 1

    # subfolder = "iYp3boUJ9j8_000550"
    # subfolder_path = os.path.join(folder_path, subfolder)

    # # 获取子文件夹中的文件数量
    # files_in_subfolder = os.listdir(subfolder_path)
    # if len(files_in_subfolder) < 12:
    #     # 如果子文件夹中的文件数少于12，提取帧
    #     origin_path = os.path.join(origin_dir, os.path.basename(subfolder_path))
    #     for frame_path in os.listdir(origin_path):
    #         full_frame_path = os.path.join(origin_path, frame_path)
    #         import pdb;pdb.set_trace()
    #         # if os.path.exists(full_frame_path.replace('frames', f'{model_name}/frames').replace('.jpg', '.npy')):
    #         #     continue
    #         frames_files.append(full_frame_path)
    #         total_files += 1

    # 提取图像特征
    for idx in tqdm(range(0, total_files, batch_size)):
        file_paths = frames_files[idx:min(total_files, idx + batch_size)]
        frame_embeddings = get_feature(model, file_paths, modality='image', device=device, model_name=model_name)
        for frame_embedding, file_path in zip(frame_embeddings, file_paths):
            os.makedirs(os.path.dirname(file_path.replace('frames', f'{model_name}/frames').replace('.jpg', '.npy')), exist_ok=True)
            if os.path.exists(file_path.replace('frames', f'{model_name}/frames').replace('.jpg', '.npy')):
                continue
            np.save(file_path.replace('frames', f'{model_name}/frames').replace('.jpg', '.npy'), frame_embedding.cpu().numpy())


if __name__ == "__main__":
    args = parse_args()

    device = "cuda:0"
    model_name = "imagebind"
    model_path = "../music/.checkpoints/imagebind_huge.pth"
    model = get_model(model_path, device)

    # 从给定目录下读取子文件夹并处理
    extract_frames_from_folder(args.in_dir, args.origin_dir, model_name, device)
