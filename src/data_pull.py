#!/usr/bin/env python3
"""
数据拉取模块 - 使用 rclone 从远程服务器拉取数据
"""

import os
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable, Generator
import json


def check_rclone_installed() -> bool:
    """检查 rclone 是否已安装"""
    return shutil.which("rclone") is not None


def get_rclone_remotes() -> list[str]:
    """获取已配置的 rclone 远程列表"""
    try:
        result = subprocess.run(
            ["rclone", "listremotes"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            remotes = [r.strip().rstrip(':') for r in result.stdout.strip().split('\n') if r.strip()]
            return remotes
        return []
    except Exception:
        return []


def list_remote_files(
    remote_name: str,
    remote_path: str,
    max_depth: int = 2
) -> list[dict]:
    """列出远程目录的文件"""
    try:
        cmd = [
            "rclone", "lsjson",
            f"{remote_name}:{remote_path}",
            "--max-depth", str(max_depth),
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            files = json.loads(result.stdout)
            return files
        return []
    except Exception as e:
        print(f"列出远程文件失败: {e}")
        return []


def get_remote_size(remote_name: str, remote_path: str) -> str:
    """获取远程目录大小"""
    try:
        cmd = [
            "rclone", "size",
            f"{remote_name}:{remote_path}",
            "--json"
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0:
            data = json.loads(result.stdout)
            size_bytes = data.get("bytes", 0)
            count = data.get("count", 0)
            
            # 格式化大小
            if size_bytes < 1024:
                size_str = f"{size_bytes} B"
            elif size_bytes < 1024 * 1024:
                size_str = f"{size_bytes / 1024:.2f} KB"
            elif size_bytes < 1024 * 1024 * 1024:
                size_str = f"{size_bytes / (1024 * 1024):.2f} MB"
            else:
                size_str = f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"
            
            return f"{count} 个文件, 总大小: {size_str}"
        return "无法获取大小"
    except Exception as e:
        return f"获取大小失败: {e}"


def sync_data(
    remote_name: str,
    remote_path: str,
    local_path: str,
    options: list[str] = None,
    include_pattern: str = None,
    exclude_pattern: str = None,
    dry_run: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Generator[str, None, bool]:
    """
    使用 rclone 同步数据
    
    Args:
        remote_name: rclone 远程名称
        remote_path: 远程路径
        local_path: 本地保存路径
        options: 额外的 rclone 选项
        include_pattern: 包含文件模式
        exclude_pattern: 排除文件模式
        dry_run: 是否仅模拟运行
        progress_callback: 进度回调函数
    
    Yields:
        进度信息字符串
    
    Returns:
        是否成功
    """
    if not check_rclone_installed():
        yield "❌ 错误: rclone 未安装，请先安装 rclone"
        return False
    
    # 创建本地目录
    local_dir = Path(local_path)
    local_dir.mkdir(parents=True, exist_ok=True)
    
    # 构建命令
    cmd = [
        "rclone", "sync",
        f"{remote_name}:{remote_path}",
        str(local_dir),
        "--progress",
        "-v",
    ]
    
    # 添加额外选项
    if options:
        cmd.extend(options)
    
    if include_pattern:
        cmd.extend(["--include", include_pattern])
    
    if exclude_pattern:
        cmd.extend(["--exclude", exclude_pattern])
    
    if dry_run:
        cmd.append("--dry-run")
    
    yield f"📡 开始同步数据..."
    yield f"源: {remote_name}:{remote_path}"
    yield f"目标: {local_path}"
    yield f"命令: {' '.join(cmd)}"
    yield "-" * 50
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        for line in process.stdout:
            line = line.strip()
            if line:
                yield line
                if progress_callback:
                    progress_callback(line)
        
        process.wait()
        
        if process.returncode == 0:
            yield "-" * 50
            yield "✅ 数据同步完成!"
            return True
        else:
            yield "-" * 50
            yield f"❌ 同步失败，返回码: {process.returncode}"
            return False
            
    except subprocess.TimeoutExpired:
        process.kill()
        yield "❌ 同步超时"
        return False
    except Exception as e:
        yield f"❌ 同步出错: {str(e)}"
        return False


def copy_single_file(
    remote_name: str,
    remote_file: str,
    local_path: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Generator[str, None, bool]:
    """复制单个文件"""
    if not check_rclone_installed():
        yield "❌ 错误: rclone 未安装"
        return False
    
    local_dir = Path(local_path)
    local_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "rclone", "copy",
        f"{remote_name}:{remote_file}",
        str(local_dir),
        "--progress",
        "-v",
    ]
    
    yield f"📥 复制文件: {remote_file}"
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        
        for line in process.stdout:
            line = line.strip()
            if line:
                yield line
        
        process.wait()
        
        if process.returncode == 0:
            yield "✅ 复制完成!"
            return True
        else:
            yield f"❌ 复制失败"
            return False
            
    except Exception as e:
        yield f"❌ 复制出错: {str(e)}"
        return False


def setup_rclone_remote(
    remote_name: str,
    remote_type: str,
    host: str,
    user: str,
    key_file: str = None,
    port: int = 22,
) -> tuple[bool, str]:
    """
    设置 rclone 远程配置
    
    Args:
        remote_name: 远程名称
        remote_type: 远程类型 (sftp, s3, etc.)
        host: 主机地址
        user: 用户名
        key_file: SSH 密钥文件路径
        port: 端口号
    
    Returns:
        (成功与否, 消息)
    """
    try:
        # 检查是否已存在
        existing_remotes = get_rclone_remotes()
        if remote_name in existing_remotes:
            return True, f"远程 '{remote_name}' 已存在"
        
        if remote_type == "sftp":
            cmd = [
                "rclone", "config", "create",
                remote_name, "sftp",
                f"host={host}",
                f"user={user}",
                f"port={port}",
            ]
            if key_file:
                cmd.append(f"key_file={key_file}")
        else:
            return False, f"不支持的远程类型: {remote_type}"
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            return True, f"✅ 远程 '{remote_name}' 配置成功"
        else:
            return False, f"❌ 配置失败: {result.stderr}"
            
    except Exception as e:
        return False, f"❌ 配置出错: {str(e)}"


if __name__ == "__main__":
    # 测试代码
    print("已配置的远程:", get_rclone_remotes())

