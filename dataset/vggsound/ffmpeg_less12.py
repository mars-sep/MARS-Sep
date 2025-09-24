import os
import subprocess

# 设置路径
frames_dir = '/root/autodl-tmp/datasets/VGGSOUND/frames'
videos_dir = '/root/autodl-tmp/datasets/VGGSOUND/video'


# 遍历 frames 目录下所有子文件夹
for subfolder in os.listdir(frames_dir):
    subfolder_path = os.path.join(frames_dir, subfolder)
    
    # 检查是否是目录
    if not os.path.isdir(subfolder_path):
        continue
    
    # 获取子文件夹内的文件数量
    files_in_subfolder = os.listdir(subfolder_path)
    if len(files_in_subfolder) < 12:
        # 如果文件数量少于 12，执行 ffmpeg 命令
        
        # 视频文件路径
        video_file_path = os.path.join(videos_dir, f"{subfolder}.mp4")
        
        # 确保视频文件存在
        if os.path.exists(video_file_path):
            print(f"Extracting frames from video: {video_file_path}")
            # 使用 ffmpeg 命令提取图片并覆盖原有图片
            ffmpeg_command = [
                'ffmpeg',
                '-loglevel', 'error',  # 只显示错误
                '-y',                  # 自动覆盖已存在的文件
                '-i', video_file_path, # 输入视频文件路径
                '-r', '1',             # 每秒提取一帧
                '-threads', '8',
                os.path.join(subfolder_path, '%06d.jpg')  # 输出路径和文件名格式
            ]
            subprocess.run(ffmpeg_command)
        else:
            print(f"Video file not found: {video_file_path}")
