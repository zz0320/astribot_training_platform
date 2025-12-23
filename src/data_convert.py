#!/usr/bin/env python3
"""
数据转换模块 - 将原始 ROS Bag 数据转换为 LeRobot 格式
"""

import os
import sys
import subprocess
from pathlib import Path
from typing import Optional, Callable, Generator
import json


# 转换器路径
CONVERTER_PATH = Path("/root/astribot_lerobot_converter")
CONVERTER_SCRIPT = CONVERTER_PATH / "convert.py"


def get_raw_data_sources(base_dir: str) -> list[dict]:
    """
    获取原始数据源列表
    
    Returns:
        包含数据源信息的字典列表
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        return []
    
    sources = []
    
    for item in sorted(base_path.iterdir()):
        if item.is_dir():
            # 检查是否包含 rosbag
            bag_path = item / "record" / "raw_data.bag"
            if bag_path.exists():
                # 获取元数据
                meta_path = item / "meta.json"
                meta = {}
                if meta_path.exists():
                    try:
                        with open(meta_path) as f:
                            meta = json.load(f)
                    except:
                        pass
                
                size = get_dir_size(item)
                sources.append({
                    "name": item.name,
                    "path": str(item),
                    "type": "directory",
                    "size": size,
                    "task": meta.get("task", "未知"),
                    "has_bag": True,
                })
            else:
                # 检查目录内是否有 tar 文件 (astribot_rawdata 格式)
                tar_files = list(item.glob("*.tar"))
                if tar_files:
                    tar_file = tar_files[0]
                    size = tar_file.stat().st_size
                    # 从文件名提取任务描述 (格式: 任务名_场景_id.tar)
                    tar_name = tar_file.stem
                    parts = tar_name.rsplit('_', 1)
                    task = parts[0] if len(parts) > 1 else tar_name
                    
                    sources.append({
                        "name": item.name,
                        "path": str(tar_file),
                        "type": "tar",
                        "size": format_size(size),
                        "task": task,
                        "has_bag": True,
                    })
        
        elif item.suffix == '.tar':
            size = item.stat().st_size
            tar_name = item.stem
            parts = tar_name.rsplit('_', 1)
            task = parts[0] if len(parts) > 1 else tar_name
            
            sources.append({
                "name": item.name,
                "path": str(item),
                "type": "tar",
                "size": format_size(size),
                "task": task,
                "has_bag": True,
            })
    
    return sources


def get_dir_size(path: Path) -> str:
    """获取目录大小"""
    try:
        total = 0
        for p in path.rglob('*'):
            if p.is_file():
                total += p.stat().st_size
        return format_size(total)
    except:
        return "未知"


def format_size(size_bytes: int) -> str:
    """格式化文件大小"""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def get_lerobot_datasets(base_dir: str) -> list[dict]:
    """
    获取已转换的 LeRobot 数据集列表
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        return []
    
    datasets = []
    
    for item in sorted(base_path.iterdir()):
        if item.is_dir():
            info_path = item / "meta" / "info.json"
            if info_path.exists():
                try:
                    with open(info_path) as f:
                        info = json.load(f)
                    
                    # 使用目录名作为默认 repo_id
                    repo_id = info.get("repo_id") or f"local/{item.name}"
                    
                    datasets.append({
                        "name": item.name,
                        "path": str(item),
                        "repo_id": repo_id,
                        "robot_type": info.get("robot_type", "未知"),
                        "fps": info.get("fps", 0),
                        "total_episodes": info.get("total_episodes", 0),
                        "total_frames": info.get("total_frames", 0),
                    })
                except Exception as e:
                    print(f"读取数据集信息失败 {item}: {e}")
    
    return datasets


def get_dataset_info(dataset_path: str) -> dict:
    """获取数据集详细信息"""
    path = Path(dataset_path)
    info_path = path / "meta" / "info.json"
    
    if not info_path.exists():
        return {"error": "数据集不存在或格式无效"}
    
    try:
        with open(info_path) as f:
            info = json.load(f)
        
        # 获取 features
        features = info.get("features", {})
        
        # 获取 tasks
        tasks_path = path / "meta" / "tasks.json"
        tasks = []
        if tasks_path.exists():
            with open(tasks_path) as f:
                tasks = json.load(f)
        
        return {
            "repo_id": info.get("repo_id", "未知"),
            "robot_type": info.get("robot_type", "未知"),
            "fps": info.get("fps", 0),
            "total_episodes": info.get("total_episodes", 0),
            "total_frames": info.get("total_frames", 0),
            "total_tasks": info.get("total_tasks", 0),
            "video_backend": info.get("video_backend", "未知"),
            "features": list(features.keys()),
            "tasks": tasks[:10],  # 只返回前10个任务
        }
    except Exception as e:
        return {"error": str(e)}


def convert_data(
    input_path: str,
    output_dir: str,
    repo_id: str,
    task_description: str = None,
    merge_episodes: bool = True,
    fps: int = 30,
    workers: int = 1,
) -> Generator[str, None, bool]:
    """
    执行数据转换
    
    Args:
        input_path: 输入路径 (目录或 tar 文件)
        output_dir: 输出目录
        repo_id: LeRobot repo_id
        task_description: 任务描述
        merge_episodes: 是否合并 episodes
        fps: 帧率
        workers: 并行工作进程数
    
    Yields:
        转换进度信息
    
    Returns:
        是否成功
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    
    # 检查输入路径
    if not input_path.exists():
        yield f"❌ 输入路径不存在: {input_path}"
        return False
    
    # 检查转换脚本
    if not CONVERTER_SCRIPT.exists():
        yield f"❌ 转换脚本不存在: {CONVERTER_SCRIPT}"
        yield "请确保 astribot_lerobot_converter 已正确安装"
        return False
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 构建命令
    cmd = [
        sys.executable,
        str(CONVERTER_SCRIPT),
        str(input_path),
        "-o", str(output_dir),
        "--repo-id", repo_id,
    ]
    
    if task_description:
        cmd.extend(["--task", task_description])
    
    if not merge_episodes:
        cmd.extend(["--separate", "--workers", str(workers)])
    
    yield "🔄 开始数据转换..."
    yield f"输入: {input_path}"
    yield f"输出: {output_dir}"
    yield f"Repo ID: {repo_id}"
    yield f"合并 Episodes: {merge_episodes}"
    yield "-" * 50
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(CONVERTER_PATH),
            env={**os.environ, "PYTHONUNBUFFERED": "1"}
        )
        
        for line in process.stdout:
            line = line.strip()
            if line:
                yield line
        
        process.wait()
        
        if process.returncode == 0:
            yield "-" * 50
            yield "✅ 数据转换完成!"
            
            # 显示转换结果
            info = get_dataset_info(str(output_dir))
            if "error" not in info:
                yield f"📊 数据集统计:"
                yield f"   - Episodes: {info.get('total_episodes', 0)}"
                yield f"   - 总帧数: {info.get('total_frames', 0)}"
                yield f"   - FPS: {info.get('fps', 0)}"
            
            return True
        else:
            yield "-" * 50
            yield f"❌ 转换失败，返回码: {process.returncode}"
            return False
            
    except Exception as e:
        yield f"❌ 转换出错: {str(e)}"
        return False


def validate_dataset(dataset_path: str) -> Generator[str, None, bool]:
    """
    验证 LeRobot 数据集
    """
    path = Path(dataset_path)
    
    yield f"🔍 验证数据集: {path.name}"
    
    # 检查必需文件
    required_files = [
        "meta/info.json",
        "meta/episodes.json",
        "meta/stats.json",
    ]
    
    for rf in required_files:
        rf_path = path / rf
        if rf_path.exists():
            yield f"  ✓ {rf}"
        else:
            yield f"  ✗ {rf} (缺失)"
            return False
    
    # 检查视频目录
    video_dir = path / "videos"
    if video_dir.exists():
        video_count = len(list(video_dir.rglob("*.mp4")))
        yield f"  ✓ videos/ ({video_count} 个视频文件)"
    else:
        yield f"  ⚠ videos/ (不存在，可能使用图像格式)"
    
    # 检查数据文件
    data_dir = path / "data"
    if data_dir.exists():
        parquet_count = len(list(data_dir.rglob("*.parquet")))
        yield f"  ✓ data/ ({parquet_count} 个 parquet 文件)"
    else:
        yield f"  ✗ data/ (缺失)"
        return False
    
    yield "-" * 50
    yield "✅ 数据集验证通过!"
    return True


if __name__ == "__main__":
    # 测试代码
    print("原始数据源:", get_raw_data_sources("/root/astribot_raw_datasets"))
    print("LeRobot 数据集:", get_lerobot_datasets("/root/lerobot_datasets"))

