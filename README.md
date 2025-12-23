# 🤖 Astribot Training Platform

一个集成化的 Astribot 机器人模型训练平台，提供数据拉取、格式转换、模型训练的完整工作流程。

## ✨ 功能特性

### 📥 数据拉取
- 使用 **rclone** 从远程服务器同步数据
- 支持 SFTP、S3 等多种远程存储
- 支持断点续传和增量同步
- 可配置包含/排除模式

### 🔄 数据转换
- 将 Astribot ROS Bag 数据转换为 LeRobot 3.0 格式
- 支持目录和 tar 文件输入
- 支持多 Episode 合并或分离
- 自动生成数据集统计信息

### 🎯 模型训练
- 支持多种策略类型：
  - **ACT** (Action Chunking Transformer) - 适合精细操作
  - **Diffusion** - 适合复杂动作序列
  - **TD-MPC** - 基于模型的强化学习
  - **VQ-BeT** - 向量量化行为 Transformer
- 完整的训练参数配置
- 实时训练日志显示
- 支持 WandB 集成

### 📦 模型管理
- 查看已训练模型列表
- 模型详情和检查点管理
- 模型导出功能

## 🚀 快速开始

### 1. 安装依赖

```bash
cd /root/astribot_training_platform
pip install -r requirements.txt
```

### 2. 配置 rclone (可选，用于数据拉取)

```bash
# 安装 rclone
curl https://rclone.org/install.sh | sudo bash

# 配置远程
rclone config
```

### 3. 启动平台

```bash
# 使用启动脚本
./run.sh

# 或者直接运行
python app.py
```

### 4. 访问界面

打开浏览器访问: `http://localhost:7860`

## 📁 项目结构

```
astribot_training_platform/
├── app.py                 # Gradio 主界面
├── run.sh                 # 启动脚本
├── requirements.txt       # Python 依赖
├── README.md             # 说明文档
├── config/
│   └── default_config.yaml   # 默认配置
├── src/
│   ├── __init__.py
│   ├── data_pull.py      # 数据拉取模块
│   ├── data_convert.py   # 数据转换模块
│   └── train.py          # 训练模块
└── logs/                  # 日志目录
```

## ⚙️ 配置说明

编辑 `config/default_config.yaml` 修改默认配置：

```yaml
# 数据路径配置
paths:
  raw_data_dir: /root/astribot_raw_datasets
  lerobot_data_dir: /root/lerobot_datasets
  output_dir: /root/outputs

# rclone 配置
rclone:
  remote_name: astribot_server
  remote_path: /data/astribot_recordings

# 训练配置
training:
  default_policy: act
  defaults:
    steps: 50000
    batch_size: 8
```

## 📖 使用指南

### 数据拉取

1. 在 "数据拉取" 标签页选择已配置的远程
2. 设置远程路径和本地保存路径
3. 点击 "开始拉取" 开始同步数据

### 数据转换

1. 在 "数据转换" 标签页选择原始数据源
2. 设置输出目录和 Repo ID
3. 配置任务描述（可选）
4. 点击 "开始转换" 执行转换

### 模型训练

1. 在 "模型训练" 标签页选择转换好的数据集
2. 选择策略类型 (ACT/Diffusion 等)
3. 配置训练参数
4. 点击 "开始训练" 启动训练

## 🔧 命令行参数

```bash
./run.sh [选项]

选项:
  --port PORT    指定端口 (默认: 7860)
  --host HOST    指定主机 (默认: 0.0.0.0)
  --share        创建公开链接 (Gradio share)
  -h, --help     显示帮助信息
```

## 📝 依赖项目

- [LeRobot](https://github.com/huggingface/lerobot) - 机器人学习框架
- [astribot_lerobot_converter](../astribot_lerobot_converter) - 数据格式转换器
- [Gradio](https://gradio.app/) - Web UI 框架
- [rclone](https://rclone.org/) - 数据同步工具

## ❓ 常见问题

### Q: 训练时出现 CUDA 内存不足
A: 尝试减小 batch_size 或使用梯度累积

### Q: rclone 连接失败
A: 检查远程配置是否正确，确保 SSH 密钥已配置

### Q: 数据转换失败
A: 确保原始数据格式正确，检查 ROS bag 文件是否完整

## 📄 License

MIT License

---

**Astribot Training Platform** - 让机器人训练更简单 🚀

