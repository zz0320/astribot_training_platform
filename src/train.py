#!/usr/bin/env python3
"""
训练模块 - 使用 LeRobot 训练策略模型
Training Module - Train policies using LeRobot
支持单卡/多卡训练 / Supports single/multi-GPU training
"""

import os
import sys
import subprocess
import signal
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Generator, List, Dict
import json
import psutil

# LeRobot 路径
LEROBOT_PATH = Path("/root/lerobot")
LEROBOT_SRC = LEROBOT_PATH / "src"

# 全局变量：训练进程管理（支持多任务）
_training_processes: Dict[str, subprocess.Popen] = {}
_training_info: Dict[str, dict] = {}


# ============================================================================
# GPU 监控 / GPU Monitoring
# ============================================================================

def get_gpu_info() -> List[Dict]:
    """
    获取 GPU 信息
    Get GPU information using nvidia-smi
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit',
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode != 0:
            return []
        
        gpus = []
        for line in result.stdout.strip().split('\n'):
            if line:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 9:
                    gpus.append({
                        'index': int(parts[0]),
                        'name': parts[1],
                        'memory_total': int(float(parts[2])),  # MB
                        'memory_used': int(float(parts[3])),   # MB
                        'memory_free': int(float(parts[4])),   # MB
                        'utilization': int(float(parts[5])),   # %
                        'temperature': int(float(parts[6])),   # °C
                        'power_draw': float(parts[7]) if parts[7] != '[N/A]' else 0,  # W
                        'power_limit': float(parts[8]) if parts[8] != '[N/A]' else 0,  # W
                    })
        return gpus
    except Exception as e:
        return []


def get_gpu_processes() -> List[Dict]:
    """
    获取 GPU 进程信息
    Get GPU process information
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory,process_name',
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode != 0:
            return []
        
        processes = []
        for line in result.stdout.strip().split('\n'):
            if line:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 4:
                    processes.append({
                        'pid': int(parts[0]),
                        'gpu_uuid': parts[1],
                        'memory_used': int(float(parts[2])),  # MB
                        'name': parts[3],
                    })
        return processes
    except Exception:
        return []


def get_available_gpus() -> List[str]:
    """
    获取可用的 GPU 列表
    Get list of available GPUs
    """
    gpus = get_gpu_info()
    if not gpus:
        return ['cpu']
    
    gpu_list = ['cuda']  # 默认所有 GPU
    for gpu in gpus:
        gpu_list.append(f"cuda:{gpu['index']}")
    gpu_list.append('cpu')
    return gpu_list


def check_accelerate_installed() -> bool:
    """检查 accelerate 是否安装"""
    try:
        import accelerate
        return True
    except ImportError:
        return False


# ============================================================================
# 策略配置 / Policy Configuration
# ============================================================================

def get_available_policies() -> list[str]:
    """获取可用的策略类型"""
    return ["act", "diffusion", "tdmpc", "vqbet", "pi0", "pi05", "smolvla", "groot", "xvla", "sac"]


def get_policy_description(policy_type: str) -> str:
    """获取策略描述"""
    descriptions = {
        "act": "Action Chunking Transformer (ACT) - 适合精细操作任务",
        "diffusion": "Diffusion Policy - 扩散模型生成动作",
        "tdmpc": "TD-MPC - 基于模型的强化学习",
        "vqbet": "VQ-BeT - 向量量化行为 Transformer",
        "pi0": "π₀ - 视觉语言动作模型",
        "pi05": "π₀.5 - Pi-Zero 升级版",
        "smolvla": "SmolVLA - 轻量级 VLA",
        "groot": "GR00T - NVIDIA 基础模型",
        "xvla": "XVLA - 扩展 VLA",
        "sac": "SAC - Soft Actor-Critic RL",
    }
    return descriptions.get(policy_type, "未知策略类型")


# 策略特定参数配置
POLICY_PARAMS = {
    'act': {
        'basic': ['chunk_size', 'n_action_steps', 'n_obs_steps'],
        'model': ['dim_model', 'n_heads', 'dim_feedforward', 'n_encoder_layers', 'n_decoder_layers'],
        'vae': ['use_vae', 'latent_dim', 'kl_weight'],
        'vision': ['vision_backbone', 'pretrained_backbone_weights'],
        'other': ['dropout'],
    },
    'diffusion': {
        'basic': ['horizon', 'n_action_steps', 'n_obs_steps'],
        'diffusion': ['noise_scheduler_type', 'num_train_timesteps', 'num_inference_steps', 'beta_schedule', 'beta_start', 'beta_end'],
        'unet': ['down_dims', 'kernel_size', 'n_groups', 'diffusion_step_embed_dim'],
        'vision': ['vision_backbone', 'crop_shape', 'spatial_softmax_num_keypoints'],
    },
    'tdmpc': {
        'basic': ['horizon', 'n_action_steps', 'n_action_repeats'],
        'mpc': ['use_mpc', 'cem_iterations', 'n_gaussian_samples', 'n_pi_samples', 'n_elites'],
        'model': ['latent_dim', 'mlp_dim', 'q_ensemble_size'],
        'loss': ['reward_coeff', 'value_coeff', 'consistency_coeff', 'pi_coeff'],
    },
    'vqbet': {
        'basic': ['n_action_pred_token', 'action_chunk_size', 'n_obs_steps'],
        'vqvae': ['n_vqvae_training_steps', 'vqvae_n_embed', 'vqvae_embedding_dim'],
        'gpt': ['gpt_block_size', 'gpt_n_layer', 'gpt_n_head', 'gpt_hidden_dim'],
        'vision': ['vision_backbone'],
    },
    'pi0': {
        'basic': ['chunk_size', 'n_action_steps'],
        'model': ['paligemma_variant', 'action_expert_variant', 'dtype'],
        'inference': ['num_inference_steps'],
        'optimization': ['gradient_checkpointing', 'compile_model'],
    },
    'pi05': {
        'basic': ['chunk_size', 'n_action_steps'],
        'model': ['paligemma_variant', 'action_expert_variant', 'dtype'],
        'inference': ['num_inference_steps'],
        'optimization': ['gradient_checkpointing', 'compile_model'],
    },
    'smolvla': {
        'basic': ['chunk_size', 'n_action_steps'],
        'model': ['vlm_model_name', 'num_steps'],
        'finetune': ['freeze_vision_encoder', 'train_expert_only', 'train_state_proj'],
    },
    'groot': {
        'basic': ['chunk_size', 'n_action_steps'],
        'model': ['base_model_path', 'embodiment_tag'],
        'finetune': ['tune_llm', 'tune_visual', 'tune_projector', 'tune_diffusion_model'],
        'lora': ['lora_rank', 'lora_alpha', 'lora_dropout'],
    },
    'xvla': {
        'basic': ['chunk_size', 'n_action_steps'],
        'model': ['hidden_size', 'depth', 'num_heads'],
        'finetune': ['freeze_vision_encoder', 'freeze_language_encoder'],
    },
    'sac': {
        'basic': ['discount', 'temperature_init'],
        'critic': ['num_critics', 'critic_lr', 'critic_target_update_weight'],
        'actor': ['actor_lr'],
        'other': ['utd_ratio', 'online_steps'],
    },
}


# ============================================================================
# 训练命令构建 / Training Command Building
# ============================================================================

def build_train_command(
    dataset_path: str,
    repo_id: str,
    policy_type: str,
    output_dir: str,
    steps: int = 50000,
    batch_size: int = 8,
    num_workers: int = 4,
    save_freq: int = 10000,
    eval_freq: int = 0,
    log_freq: int = 200,
    seed: int = 1000,
    device: str = "cuda",
    wandb_enable: bool = False,
    wandb_project: str = "astribot-lerobot",
    resume: bool = False,
    resume_path: str = None,
    multi_gpu: bool = False,
    num_gpus: int = 1,
    mixed_precision: str = "no",
    extra_args: List[str] = None,
) -> list[str]:
    """
    构建 lerobot-train 命令
    Build lerobot-train command
    """
    # 生成 policy repo_id（用于保存模型）
    # 格式: astribot/{policy_type}_{dataset_name}
    dataset_name = repo_id.split('/')[-1] if '/' in repo_id else repo_id
    policy_repo_id = f"astribot/{policy_type}_{dataset_name}"
    
    # 基础训练参数
    train_args = [
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_path}",
        f"--policy.type={policy_type}",
        f"--policy.repo_id={policy_repo_id}",
        f"--policy.push_to_hub=false",  # 禁用自动上传（网络问题）
        f"--output_dir={output_dir}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--num_workers={num_workers}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--seed={seed}",
    ]
    
    # 设备配置（多卡时不需要指定 device）
    # 注意：由于我们会设置 CUDA_VISIBLE_DEVICES，所以设备应该用 cuda:0
    if not multi_gpu:
        train_args.append("--policy.device=cuda")
    
    # eval_freq
    if eval_freq > 0:
        train_args.append(f"--eval_freq={eval_freq}")
    else:
        train_args.append("--eval_freq=-1")
    
    # WandB
    if wandb_enable:
        train_args.extend([
            "--wandb.enable=true",
            f"--wandb.project={wandb_project}",
        ])
    else:
        train_args.append("--wandb.enable=false")
    
    # Resume
    if resume and resume_path:
        train_args.extend([
            "--resume=true",
            f"--config_path={resume_path}/train_config.json",
        ])
    
    # 额外参数
    if extra_args:
        train_args.extend(extra_args)
    
    # 构建完整命令
    if multi_gpu and num_gpus > 1:
        # 使用 accelerate launch（注意：accelerate 自己会调用 python）
        cmd = [
            "accelerate", "launch",
            "--multi_gpu",
            f"--num_processes={num_gpus}",
        ]
        if mixed_precision != "no":
            cmd.append(f"--mixed_precision={mixed_precision}")
        
        # 使用 -m 模块方式运行
        cmd.extend(["-m", "lerobot.scripts.lerobot_train"])
        cmd.extend(train_args)
    else:
        # 单卡训练
        cmd = [
            sys.executable, "-m", "lerobot.scripts.lerobot_train",
        ]
        cmd.extend(train_args)
    
    return cmd


def generate_task_id() -> str:
    """生成唯一任务ID"""
    return datetime.now().strftime("%H%M%S")


def start_training(
    dataset_path: str,
    repo_id: str,
    policy_type: str,
    output_dir: str,
    steps: int = 50000,
    batch_size: int = 8,
    num_workers: int = 4,
    save_freq: int = 10000,
    eval_freq: int = 0,
    log_freq: int = 200,
    seed: int = 1000,
    device: str = "cuda",
    wandb_enable: bool = False,
    wandb_project: str = "astribot-lerobot",
    resume: bool = False,
    resume_path: str = None,
    multi_gpu: bool = False,
    num_gpus: int = 1,
    mixed_precision: str = "no",
    extra_args: List[str] = None,
    task_id: str = None,
    selected_gpus: List[int] = None,  # 新增：用户选择的 GPU 列表
) -> Generator[str, None, bool]:
    """
    启动训练 / Start training（支持多任务并行）
    
    Args:
        selected_gpus: 用户选择的 GPU 索引列表，如 [2, 3] 表示使用 GPU 2 和 3
    """
    global _training_processes, _training_info
    
    # 生成任务ID
    if task_id is None:
        task_id = generate_task_id()
    
    # 检查数据集
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        yield f"❌ 数据集路径不存在 / Dataset not found: {dataset_path}"
        return False
    
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.exists():
        yield f"❌ 无效的 LeRobot 数据集 / Invalid dataset: {dataset_path}"
        return False
    
    # 只创建父目录，让 LeRobot 自己创建最终输出目录
    output_path = Path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 构建命令
    cmd = build_train_command(
        dataset_path=str(dataset_path),
        repo_id=repo_id,
        policy_type=policy_type,
        output_dir=str(output_path),
        steps=steps,
        batch_size=batch_size,
        num_workers=num_workers,
        save_freq=save_freq,
        eval_freq=eval_freq,
        log_freq=log_freq,
        seed=seed,
        device=device,
        wandb_enable=wandb_enable,
        wandb_project=wandb_project,
        resume=resume,
        resume_path=resume_path,
        multi_gpu=multi_gpu,
        num_gpus=num_gpus,
        mixed_precision=mixed_precision,
        extra_args=extra_args,
    )
    
    yield f"🚀 启动训练任务 #{task_id}"
    yield f"📋 策略: {policy_type} | 数据集: {repo_id}"
    yield f"🔢 步数: {steps} | 批次: {batch_size}"
    if multi_gpu:
        yield f"🖥️ 多卡: {num_gpus} GPUs | 精度: {mixed_precision}"
    else:
        yield f"🖥️ 设备: {device}"
    yield "-" * 50
    
    try:
        # 设置环境变量
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{LEROBOT_SRC}:{env.get('PYTHONPATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        
        # ========== 核心改动：统一设置 CUDA_VISIBLE_DEVICES ==========
        cuda_visible_devices = None
        
        if selected_gpus and len(selected_gpus) > 0:
            # 用户明确选择了 GPU，直接使用
            cuda_visible_devices = ",".join(str(g) for g in selected_gpus)
            yield f"🔧 使用用户选择的 GPU: {cuda_visible_devices}"
        elif not multi_gpu:
            # 单卡模式：从 device 参数提取 GPU ID
            if device.startswith("cuda:"):
                cuda_visible_devices = device.split(":")[1]
        else:
            # 多卡模式但未指定 GPU：自动选择空闲的 GPU
            free_gpus = []
            try:
                import pynvml
                pynvml.nvmlInit()
                device_count = pynvml.nvmlDeviceGetCount()
                for i in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    # 如果空闲显存大于 20GB，认为是空闲的
                    if mem_info.free > 20 * 1024 * 1024 * 1024:
                        free_gpus.append(str(i))
                pynvml.nvmlShutdown()
            except:
                # 如果无法获取 GPU 信息，使用默认顺序（跳过 GPU 0）
                free_gpus = [str(i) for i in range(1, num_gpus + 1)]
            
            if len(free_gpus) >= num_gpus:
                cuda_visible_devices = ",".join(free_gpus[:num_gpus])
                yield f"🔧 自动选择空闲 GPU: {cuda_visible_devices}"
            else:
                yield f"⚠️ 可用 GPU 不足 ({len(free_gpus)} < {num_gpus})，使用默认配置"
        
        # 设置环境变量
        if cuda_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
            yield f"🔧 设置 CUDA_VISIBLE_DEVICES={cuda_visible_devices}"
            
            # 多卡训练时添加 NCCL 环境变量，提高稳定性（RTX 5090 需要）
            if multi_gpu:
                # env["NCCL_P2P_DISABLE"] = "1"  # P2P 启用
                env["NCCL_SHM_DISABLE"] = "1"  # SHM 禁用
                env["NCCL_IB_DISABLE"] = "1"   # 禁用 InfiniBand（容器环境）
                env["NCCL_DEBUG"] = "INFO"     # NCCL 调试级别
                env["TORCH_NCCL_BLOCKING_WAIT"] = "1"  # 阻塞等待，提高稳定性
                yield f"🔧 设置 NCCL 环境变量（P2P启用，SHM禁用）"
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            preexec_fn=os.setsid,
        )
        
        # 记录任务信息
        _training_processes[task_id] = process
        _training_info[task_id] = {
            "policy": policy_type,
            "dataset": repo_id,
            "steps": steps,
            "device": device if not multi_gpu else f"{num_gpus}xGPU",
            "start_time": datetime.now().strftime("%H:%M:%S"),
            "output_dir": str(output_path),
        }
        
        for line in process.stdout:
            line = line.strip()
            if line:
                yield line
        
        process.wait()
        
        if process.returncode == 0:
            yield "-" * 50
            yield f"✅ 训练任务 #{task_id} 完成!"
            return True
        else:
            yield "-" * 50
            yield f"❌ 训练任务 #{task_id} 失败 (code: {process.returncode})"
            return False
            
    except Exception as e:
        yield f"❌ 训练出错: {str(e)}"
        return False
    finally:
        # 清理已完成的任务
        if task_id in _training_processes:
            del _training_processes[task_id]
        if task_id in _training_info:
            del _training_info[task_id]


def stop_training(task_id: str = None) -> str:
    """停止训练任务 / Stop training task"""
    global _training_processes, _training_info
    
    # 如果没有指定任务ID，停止所有任务
    if task_id is None:
        if not _training_processes:
            return "没有正在运行的训练"
        
        stopped = []
        for tid in list(_training_processes.keys()):
            result = stop_training(tid)
            stopped.append(f"#{tid}: {result}")
        return "\n".join(stopped)
    
    if task_id not in _training_processes:
        return f"任务 #{task_id} 不存在"
    
    process = _training_processes[task_id]
    
    if process.poll() is not None:
        del _training_processes[task_id]
        if task_id in _training_info:
            del _training_info[task_id]
        return f"任务 #{task_id} 已结束"
    
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=10)
        del _training_processes[task_id]
        if task_id in _training_info:
            del _training_info[task_id]
        return f"✅ 任务 #{task_id} 已停止"
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        del _training_processes[task_id]
        if task_id in _training_info:
            del _training_info[task_id]
        return f"✅ 任务 #{task_id} 已强制停止"
    except Exception as e:
        return f"❌ 停止失败: {str(e)}"


def get_training_status() -> dict:
    """获取所有训练状态 / Get all training status"""
    global _training_processes, _training_info
    
    # 清理已结束的进程
    for task_id in list(_training_processes.keys()):
        if _training_processes[task_id].poll() is not None:
            del _training_processes[task_id]
            if task_id in _training_info:
                del _training_info[task_id]
    
    if not _training_processes:
        return {
            "running": False,
            "status": "空闲",
            "tasks": [],
            "count": 0,
        }
    
    tasks = []
    for task_id, process in _training_processes.items():
        info = _training_info.get(task_id, {})
        try:
            proc = psutil.Process(process.pid)
            cpu_percent = proc.cpu_percent(interval=0.1)
            memory_mb = proc.memory_info().rss / (1024 * 1024)
            tasks.append({
                "id": task_id,
                "pid": process.pid,
                "policy": info.get("policy", "?"),
                "dataset": info.get("dataset", "?"),
                "device": info.get("device", "?"),
                "start_time": info.get("start_time", "?"),
                "cpu": f"{cpu_percent:.0f}%",
                "memory": f"{memory_mb:.0f}MB",
            })
        except:
            tasks.append({
                "id": task_id,
                "pid": process.pid,
                "policy": info.get("policy", "?"),
                "dataset": info.get("dataset", "?"),
                "device": info.get("device", "?"),
                "start_time": info.get("start_time", "?"),
            })
    
    return {
        "running": True,
        "status": f"运行中 ({len(tasks)} 任务)",
        "tasks": tasks,
        "count": len(tasks),
    }


def get_running_tasks() -> List[Dict]:
    """获取运行中的任务列表"""
    status = get_training_status()
    return status.get("tasks", [])


# ============================================================================
# 模型管理 / Model Management
# ============================================================================

def get_trained_models(output_dir: str) -> list[dict]:
    """获取已训练的模型列表"""
    base_path = Path(output_dir)
    if not base_path.exists():
        return []
    
    models = []
    train_dir = base_path / "train"
    if train_dir.exists():
        base_path = train_dir
    
    for date_dir in sorted(base_path.iterdir(), reverse=True):
        if date_dir.is_dir():
            for run_dir in sorted(date_dir.iterdir(), reverse=True):
                if run_dir.is_dir():
                    config_path = run_dir / "train_config.json"
                    if config_path.exists():
                        try:
                            with open(config_path) as f:
                                config = json.load(f)
                            
                            checkpoints = sorted(run_dir.glob("checkpoint-*"))
                            latest_checkpoint = checkpoints[-1] if checkpoints else None
                            
                            models.append({
                                "name": run_dir.name,
                                "path": str(run_dir),
                                "policy_type": config.get("policy", {}).get("type", "未知"),
                                "dataset": config.get("dataset", {}).get("repo_id", "未知"),
                                "steps": config.get("steps", 0),
                                "created": date_dir.name,
                                "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint else None,
                            })
                        except:
                            pass
    
    return models


if __name__ == "__main__":
    # 测试
    print("GPU 信息:", get_gpu_info())
    print("可用策略:", get_available_policies())
