#!/bin/bash
# Astribot Training Platform - NiceGUI 版本
# Astribot Training Platform 启动脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}╔═══════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║     🤖 Astribot Training Platform                 ║${NC}"
echo -e "${BLUE}╚═══════════════════════════════════════════════════╝${NC}"
echo ""

# 检查 Python
if ! command -v python &> /dev/null; then
    echo -e "${RED}❌ Python 未找到，请先安装 Python${NC}"
    exit 1
fi

# 检查虚拟环境或 conda
if [[ -n "$CONDA_DEFAULT_ENV" ]]; then
    echo -e "${GREEN}✓ 使用 Conda 环境: $CONDA_DEFAULT_ENV${NC}"
elif [[ -n "$VIRTUAL_ENV" ]]; then
    echo -e "${GREEN}✓ 使用虚拟环境: $VIRTUAL_ENV${NC}"
else
    echo -e "${YELLOW}⚠ 未检测到虚拟环境${NC}"
fi

# 检查依赖
echo -e "${BLUE}检查依赖...${NC}"

check_package() {
    python -c "import $1" 2>/dev/null && echo -e "  ${GREEN}✓${NC} $1" || echo -e "  ${RED}✗${NC} $1 (请运行: pip install $2)"
}

check_package "gradio" "gradio"
check_package "yaml" "pyyaml"
check_package "tqdm" "tqdm"

echo ""

# 检查 rclone
if command -v rclone &> /dev/null; then
    echo -e "${GREEN}✓ rclone 已安装${NC}"
else
    echo -e "${YELLOW}⚠ rclone 未安装，数据拉取功能将不可用${NC}"
    echo -e "  安装: curl https://rclone.org/install.sh | sudo bash"
fi

# 检查 LeRobot
if [[ -d "/root/lerobot" ]]; then
    echo -e "${GREEN}✓ LeRobot 已安装${NC}"
else
    echo -e "${RED}✗ LeRobot 未找到${NC}"
fi

# 检查转换器
if [[ -d "/root/astribot_lerobot_converter" ]]; then
    echo -e "${GREEN}✓ astribot_lerobot_converter 已安装${NC}"
else
    echo -e "${RED}✗ astribot_lerobot_converter 未找到${NC}"
fi

echo ""

# 解析参数
PORT=7860
HOST="0.0.0.0"
SHARE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --share)
            SHARE=true
            shift
            ;;
        -h|--help)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --port PORT    指定端口 (默认: 7860)"
            echo "  --host HOST    指定主机 (默认: 0.0.0.0)"
            echo "  --share        创建公开链接"
            echo "  -h, --help     显示帮助信息"
            exit 0
            ;;
        *)
            echo -e "${RED}未知选项: $1${NC}"
            exit 1
            ;;
    esac
done

# 检查并清理占用端口的旧进程
OLD_PID=$(lsof -t -i:${PORT} 2>/dev/null || netstat -tlnp 2>/dev/null | grep ":${PORT}" | awk '{print $7}' | cut -d'/' -f1)
if [[ -n "$OLD_PID" ]]; then
    echo -e "${YELLOW}⚠ 检测到端口 ${PORT} 被占用 (PID: ${OLD_PID})，正在清理...${NC}"
    kill -9 $OLD_PID 2>/dev/null
    sleep 1
    echo -e "${GREEN}✓ 旧进程已清理${NC}"
fi

# 启动应用
echo -e "${GREEN}启动 Astribot Training Platform...${NC}"
echo -e "  地址: http://${HOST}:${PORT}"
echo ""

# 设置环境变量
export PYTHONPATH="${SCRIPT_DIR}:/root/lerobot/src:${PYTHONPATH}"

# 启动
if [[ "$SHARE" == true ]]; then
    python app.py --server_port "$PORT" --server_name "$HOST" --share
else
    python app.py
fi

