#!/usr/bin/env python3
"""
Astribot Training Platform - NiceGUI 版本
完全贴合 lerobot-train 实际能力
支持多卡训练和 GPU 监控
"""

import os
import sys
import asyncio
import threading
import queue
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict

from nicegui import ui, app
import yaml

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pull import (
    check_rclone_installed,
    get_rclone_remotes,
    get_remote_size,
    sync_data,
    setup_rclone_remote,
)
from src.data_convert import (
    get_raw_data_sources,
    get_lerobot_datasets,
    get_dataset_info,
    convert_data,
    validate_dataset,
)
from src.train import (
    get_available_policies,
    get_policy_description,
    start_training,
    stop_training,
    get_training_status,
    get_running_tasks,
    get_gpu_info,
    get_available_gpus,
    check_accelerate_installed,
    POLICY_PARAMS,
)
from src.components.training_panel import TrainingPanel


# ============================================================================
# 配置 Configuration
# ============================================================================

def load_config() -> dict:
    config_path = PROJECT_ROOT / "config" / "default_config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}

CONFIG = load_config()
PATHS = CONFIG.get("paths", {})

# 策略类型配置
POLICY_CONFIGS = {
    'act': {'name': 'ACT', 'desc': 'Action Chunking Transformer - 动作分块Transformer，适合精细操作'},
    'diffusion': {'name': 'Diffusion', 'desc': '扩散策略 - 基于扩散模型，适合多模态动作分布'},
    'tdmpc': {'name': 'TD-MPC', 'desc': '时序差分模型预测控制 - 基于模型的强化学习'},
    'vqbet': {'name': 'VQ-BeT', 'desc': '向量量化行为Transformer - 离散动作空间'},
    'pi0': {'name': 'π₀', 'desc': '视觉-语言-动作模型 - 大规模预训练VLA'},
    'pi05': {'name': 'π₀.5', 'desc': 'Pi-Zero增强版 - 更强的泛化能力'},
    'smolvla': {'name': 'SmolVLA', 'desc': '轻量级VLA - 适合资源受限场景'},
    'groot': {'name': 'GR00T', 'desc': 'NVIDIA基础模型 - 人形机器人专用'},
    'xvla': {'name': 'XVLA', 'desc': '扩展VLA - 支持更多模态输入'},
    'sac': {'name': 'SAC', 'desc': 'Soft Actor-Critic - 经典强化学习算法'},
}


# ============================================================================
# 辅助函数：带说明的输入组件
# ============================================================================

def labeled_number(label_cn: str, label_en: str, hint: str, value, **kwargs):
    """创建带中英文标签和说明的数字输入"""
    with ui.column().classes('gap-0'):
        el = ui.number(label=f'{label_cn} {label_en}', value=value, **kwargs).props('dense')
        el.tooltip(hint)
    return el

def labeled_select(label_cn: str, label_en: str, hint: str, options, value, **kwargs):
    """创建带中英文标签和说明的下拉选择"""
    el = ui.select(label=f'{label_cn} {label_en}', options=options, value=value, **kwargs).props('dense')
    el.tooltip(hint)
    return el

def labeled_checkbox(label_cn: str, label_en: str, hint: str, value=False, **kwargs):
    """创建带中英文标签和说明的复选框"""
    el = ui.checkbox(f'{label_cn} {label_en}', value=value, **kwargs).classes('text-sm')
    el.tooltip(hint)
    return el

def labeled_input(label_cn: str, label_en: str, hint: str, value='', **kwargs):
    """创建带中英文标签和说明的文本输入"""
    el = ui.input(label=f'{label_cn} {label_en}', value=value, **kwargs).props('dense')
    el.tooltip(hint)
    return el


# ============================================================================
# 文件浏览器组件
# ============================================================================

class FileBrowser:
    def __init__(self, initial_path: str, on_change=None, height: str = 'h-36', allow_create: bool = False):
        self.current_path = Path(initial_path) if Path(initial_path).exists() else Path("/workspace")
        self.on_change = on_change
        self.height = height
        self.allow_create = allow_create
        self.path_display = None
        self.folder_list = None
        self.new_folder_input = None
        
    def render(self):
        with ui.column().classes('w-full gap-2'):
            with ui.row().classes('w-full items-center gap-1'):
                ui.button(icon='arrow_upward', on_click=self._go_up).props('flat dense round size=sm').tooltip('上级目录 Parent')
                ui.button(icon='home', on_click=self._go_home).props('flat dense round size=sm').tooltip('根目录 Root')
                self.path_display = ui.input(value=str(self.current_path)).classes('flex-grow text-sm').props('dense borderless').on('keydown.enter', self._go_to_input)
                ui.button(icon='refresh', on_click=self._refresh).props('flat dense round size=sm').tooltip('刷新 Refresh')
            
            # 新建文件夹功能
            if self.allow_create:
                with ui.row().classes('w-full items-center gap-1'):
                    self.new_folder_input = ui.input(placeholder='新文件夹名称 New folder').classes('flex-grow text-sm').props('dense borderless')
                    ui.button(icon='create_new_folder', on_click=self._create_folder).props('flat dense round size=sm color=green').tooltip('新建文件夹 Create')
            
            self.folder_list = ui.scroll_area().classes(f'w-full {self.height} bg-slate-900/50 rounded border border-slate-700')
            self._refresh()
    
    def _create_folder(self):
        """创建新文件夹"""
        if not self.new_folder_input or not self.new_folder_input.value:
            ui.notify('请输入文件夹名称 Please enter folder name', type='warning')
            return
        
        new_path = self.current_path / self.new_folder_input.value
        try:
            new_path.mkdir(parents=True, exist_ok=True)
            ui.notify(f'✅ 已创建 Created: {new_path.name}', type='positive')
            self.new_folder_input.value = ''
            self._refresh()
            self._enter(new_path)  # 自动进入新文件夹
        except Exception as e:
            ui.notify(f'❌ 创建失败 Failed: {e}', type='negative')
    
    def _refresh(self):
        self.folder_list.clear()
        with self.folder_list:
            try:
                dirs = sorted([d for d in self.current_path.iterdir() if d.is_dir() and not d.name.startswith('.')])
                if not dirs:
                    ui.label('📭 空目录 Empty').classes('text-slate-500 text-base p-2')
                else:
                    for d in dirs[:50]:
                        with ui.row().classes('w-full items-center px-2 py-2 hover:bg-blue-600/30 cursor-pointer rounded').on('click', lambda _, p=d: self._enter(p)):
                            ui.icon('folder', color='amber-400', size='sm')
                            ui.label(d.name).classes('text-slate-300 text-base ml-2 truncate')
            except PermissionError:
                ui.label('⚠️ 无权限 No Permission').classes('text-red-400 text-sm p-2')
    
    def _enter(self, path: Path):
        self.current_path = path
        self.path_display.value = str(path)
        self._refresh()
        if self.on_change:
            self.on_change(str(path))
    
    def _go_up(self):
        if self.current_path.parent.exists():
            self._enter(self.current_path.parent)
    
    def _go_home(self):
        self._enter(Path('/workspace'))
    
    def _go_to_input(self):
        p = Path(self.path_display.value)
        if p.exists() and p.is_dir():
            self._enter(p)
        elif not p.exists() and self.allow_create:
            # 路径不存在但允许创建，则创建目录
            try:
                p.mkdir(parents=True, exist_ok=True)
                self._enter(p)
                ui.notify(f'✅ 已创建目录 Created: {p}', type='positive')
            except Exception as e:
                ui.notify(f'❌ 创建失败 Failed: {e}', type='negative')
        else:
            ui.notify('路径不存在 Path not found', type='warning')
    
    def get_path(self) -> str:
        return str(self.current_path)


# ============================================================================
# 主界面
# ============================================================================

def create_app():
    
    state = {
        'raw_dir': PATHS.get("raw_data_dir", "/workspace/astribot_rawdata"),
        'output_dir': PATHS.get("convert_output_dir", "/workspace/astribot_lerobot_001"),
        'dataset_dir': PATHS.get("lerobot_data_dir", "/workspace"),
    }
    
    # 全局样式 - 优化字体大小
    ui.add_head_html('''
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        body { 
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%); 
            min-height: 100vh; 
            font-family: 'Inter', system-ui, sans-serif;
            font-size: 16px;
        }
        .nicegui-content { padding: 16px 24px; }
        .q-tab { text-transform: none !important; font-size: 18px !important; font-weight: 600 !important; letter-spacing: 0.3px; }
        .q-field__label { font-size: 14px !important; color: #94a3b8 !important; }
        .q-field__native, .q-field__input { font-size: 16px !important; }
        .q-checkbox__label { font-size: 15px !important; }
        .q-badge { font-size: 14px !important; padding: 4px 10px !important; }
        .q-btn { font-size: 15px !important; }
        .section-title { font-size: 17px; font-weight: 600; margin-bottom: 14px; letter-spacing: 0.2px; }
        .q-textarea .q-field__native { font-size: 14px !important; line-height: 1.5 !important; }
    </style>
    ''')
    
    # ========== 头部 ==========
    with ui.row().classes('w-full items-center justify-between px-4 py-2 bg-slate-900/80 backdrop-blur border-b border-slate-700 mb-3'):
        with ui.row().classes('items-center gap-3'):
            ui.icon('precision_manufacturing', size='lg', color='indigo-400')
            ui.label('Astribot Training Platform').classes('text-xl font-bold text-slate-100')
            ui.badge('v1.3', color='indigo').props('outline')
        
        # GPU 状态快览
        with ui.row().classes('items-center gap-2'):
            gpus = get_gpu_info()
            if gpus:
                for gpu in gpus[:4]:
                    mem_pct = int(gpu['memory_used'] / gpu['memory_total'] * 100) if gpu['memory_total'] > 0 else 0
                    color = 'green' if mem_pct < 70 else ('yellow' if mem_pct < 90 else 'red')
                    ui.badge(f"GPU{gpu['index']}: {gpu['utilization']}% | {mem_pct}%", color=color).props('outline')
            else:
                ui.badge('No GPU', color='grey').props('outline')
    
    # ========== Tabs ==========
    with ui.column().classes('w-full mx-auto'):
        
        with ui.tabs().classes('w-full').props('align=left active-color=indigo indicator-color=indigo') as tabs:
            tab_pull = ui.tab('pull', label='📥 数据拉取 Data Pull')
            tab_convert = ui.tab('convert', label='🔄 数据转换 Convert')
            tab_train = ui.tab('train', label='🎯 模型训练 Training')
            tab_gpu = ui.tab('gpu', label='🖥️ GPU监控 Monitor')
        
        with ui.tab_panels(tabs, value=tab_pull).classes('w-full bg-transparent'):
            
            # ==================== 数据拉取 (第一个Tab) ====================
            with ui.tab_panel(tab_pull).classes('p-0'):
                # 使用 splitter 实现可拖动调整大小
                with ui.splitter(value=55).classes('w-full h-[calc(100vh-160px)]') as pull_splitter:
                    with pull_splitter.before:
                        with ui.column().classes('w-full h-full gap-3 pr-2'):
                            with ui.card().classes('w-full flex-1 bg-slate-800/70 border border-slate-700 p-4 rounded-lg'):
                                ui.label('☁️ 远程数据同步 Remote Data Sync').classes('section-title text-cyan-400')
                                
                                rclone_ok = check_rclone_installed()
                                with ui.row().classes('items-center gap-3 mb-3'):
                                    ui.badge('rclone ' + ('✅ 已安装' if rclone_ok else '❌ 未安装'), color='green' if rclone_ok else 'red')
                                    if not rclone_ok:
                                        ui.label('curl https://rclone.org/install.sh | sudo bash').classes('text-xs text-yellow-400')
                                
                                remotes = get_rclone_remotes()
                                remote_sel = labeled_select('远程服务器', 'Server', '已配置的rclone远程服务器', remotes, remotes[0] if remotes else None).classes('w-full')
                                remote_path = labeled_input('远程路径', 'Remote', '服务器上的数据路径', '/data/astribot_recordings').classes('w-full mt-2')
                                
                                with ui.row().classes('w-full items-end gap-2 mt-2'):
                                    local_path = labeled_input('本地路径', 'Local', '下载保存位置', PATHS.get("raw_data_dir", "/workspace/astribot_rawdata")).classes('flex-1')
                                    
                                    async def ensure_local_dir():
                                        p = Path(local_path.value)
                                        if not p.exists():
                                            try:
                                                p.mkdir(parents=True, exist_ok=True)
                                                ui.notify(f'✅ 已创建: {p}', type='positive')
                                            except Exception as e:
                                                ui.notify(f'❌ 创建失败: {e}', type='negative')
                                        else:
                                            ui.notify(f'✅ 目录已存在', type='info')
                                    
                                    ui.button(icon='create_new_folder', on_click=ensure_local_dir).props('flat round size=sm color=green').tooltip('创建目录')
                                
                                with ui.row().classes('gap-2 mt-3'):
                                    async def check_size():
                                        if remote_sel.value:
                                            pull_log.value = f'📊 检查远程目录大小...\n\n{get_remote_size(remote_sel.value, remote_path.value)}'
                                        else:
                                            ui.notify('请先选择远程服务器', type='warning')
                                    async def start_pull():
                                        if remote_sel.value:
                                            pull_log.value = '📥 开始拉取数据...\n\n'
                                            for line in sync_data(remote_sel.value, remote_path.value, local_path.value):
                                                pull_log.value += line + '\n'
                                        else:
                                            ui.notify('请先选择远程服务器', type='warning')
                                    ui.button('📊 检查大小', on_click=check_size).props('outline')
                                    ui.button('📥 开始拉取', on_click=start_pull).props('color=primary')
                            
                            with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-4 rounded-lg'):
                                ui.label('➕ 添加远程服务器 Add Remote').classes('section-title text-violet-400')
                                with ui.row().classes('w-full gap-2'):
                                    new_remote_name = labeled_input('名称', '', '服务器名', '').classes('flex-1')
                                    new_remote_host = labeled_input('主机', '', 'IP/域名', '').classes('flex-1')
                                    new_remote_user = labeled_input('用户', '', 'SSH用户', '').classes('w-24')
                                
                                async def add_new_remote():
                                    if not new_remote_name.value or not new_remote_host.value:
                                        ui.notify('请填写名称和主机', type='warning')
                                        return
                                    r, msg = setup_rclone_remote(new_remote_name.value, "sftp", new_remote_host.value, new_remote_user.value, "~/.ssh/id_rsa", 22)
                                    ui.notify(msg, type='positive' if r else 'negative')
                                
                                ui.button('➕ 添加 Add', on_click=add_new_remote).classes('w-full mt-2').props('outline')
                    
                    with pull_splitter.after:
                        with ui.card().classes('w-full h-full bg-slate-900/80 border border-slate-700 p-4 rounded-lg ml-2'):
                            ui.label('📋 同步日志 Sync Log').classes('text-lg font-semibold text-slate-300 mb-2')
                            pull_log = ui.textarea(value='选择远程服务器后，点击"检查大小"查看数据量\n点击"开始拉取"下载数据到本地\n\n拖动中间分割线可调整区域大小 ↔️').classes('w-full h-[calc(100%-40px)] font-mono text-sm text-green-400').props('readonly bg-color=grey-10')
            
            # ==================== 数据转换 ====================
            with ui.tab_panel(tab_convert).classes('p-0'):
                # 上下分栏：上面是浏览器+配置，下面是日志
                with ui.splitter(value=55, horizontal=True).classes('w-full h-[calc(100vh-160px)]') as convert_v_splitter:
                    with convert_v_splitter.before:
                        # 左右分栏：浏览器 | 配置
                        with ui.splitter(value=65).classes('w-full h-full') as convert_h_splitter:
                            with convert_h_splitter.before:
                                with ui.row().classes('w-full h-full gap-2 pr-2'):
                                    # 原始数据目录
                                    with ui.card().classes('flex-1 bg-slate-800/70 border border-slate-700 p-3 rounded-lg h-full'):
                                        ui.label('📁 原始数据 Raw Data').classes('section-title text-blue-400')
                                        raw_browser = FileBrowser(state['raw_dir'], on_change=lambda p: state.update({'raw_dir': p}), height='h-[calc(100%-50px)]')
                                        raw_browser.render()
                                    
                                    # 输出目录
                                    with ui.card().classes('flex-1 bg-slate-800/70 border border-slate-700 p-3 rounded-lg h-full'):
                                        ui.label('💾 输出目录 Output (可新建)').classes('section-title text-green-400')
                                        output_browser = FileBrowser(state['output_dir'], on_change=lambda p: state.update({'output_dir': p}), height='h-[calc(100%-70px)]', allow_create=True)
                                        output_browser.render()
                            
                            with convert_h_splitter.after:
                                with ui.card().classes('w-full h-full bg-slate-800/70 border border-slate-700 p-3 rounded-lg ml-2'):
                                    ui.label('⚙️ 配置 Config').classes('section-title text-amber-400')
                                    repo_input = labeled_input('仓库ID', 'Repo', '数据集标识符', 'astribot/dataset').classes('w-full')
                                    task_input = labeled_input('任务', 'Task', '任务描述（可选）', '').classes('w-full mt-2')
                                    
                                    with ui.row().classes('w-full gap-2 mt-2 items-center'):
                                        merge_cb = labeled_checkbox('合并', 'Merge', '合并多数据源', True)
                                        workers_num = labeled_number('并行', '', '并行数', 1, min=1, max=8).classes('w-16')
                                    
                                    ui.separator().classes('my-2')
                                    
                                    with ui.row().classes('w-full gap-2'):
                                        async def scan_sources():
                                            sources = get_raw_data_sources(raw_browser.get_path())
                                            convert_info.value = f"发现 {len(sources)} 个数据源\n\n" + "\n".join([f"• {s['name']}" for s in sources[:20]])
                                        
                                        async def start_convert():
                                            convert_log.value = '🔄 开始转换...\n\n'
                                            for line in convert_data(raw_browser.get_path(), output_browser.get_path(), repo_input.value, task_input.value or None, merge_cb.value, workers=int(workers_num.value)):
                                                convert_log.value += line + '\n'
                                        
                                        ui.button('🔍 扫描', on_click=scan_sources).classes('flex-1').props('outline')
                                        ui.button('🔄 转换', on_click=start_convert).classes('flex-1').props('color=primary')
                                    
                                    ui.separator().classes('my-2')
                                    ui.label('📊 扫描结果').classes('text-sm text-slate-400')
                                    convert_info = ui.textarea(value='点击"扫描"查看数据\n\n↔️ 拖动分割线调整大小').classes('w-full flex-1').props('readonly bg-color=grey-10')
                    
                    with convert_v_splitter.after:
                        with ui.card().classes('w-full h-full bg-slate-900/80 border border-slate-700 p-3 rounded-lg mt-2'):
                            ui.label('📋 转换日志 Log').classes('text-lg font-semibold text-slate-300 mb-2')
                            convert_log = ui.textarea().classes('w-full h-[calc(100%-40px)] font-mono text-sm text-green-400').props('readonly bg-color=grey-10')
            
            # ==================== 模型训练 ====================
            with ui.tab_panel(tab_train).classes('p-0'):
                # 使用新的训练面板组件
                training_panel = TrainingPanel(
                    dataset_dir=state['dataset_dir'],
                    output_dir=PATHS.get("output_dir", "/root/outputs")
                )
                training_panel.render()
            
            # ==================== GPU 监控 ====================
            with ui.tab_panel(tab_gpu).classes('p-0'):
                gpu_container = ui.column().classes('w-full gap-4')
                auto_refresh_enabled = {'value': False}
                auto_refresh_timer = {'ref': None}
                
                def refresh_gpu():
                    gpu_container.clear()
                    gpus = get_gpu_info()
                    
                    with gpu_container:
                        if not gpus:
                            with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-6 rounded-lg'):
                                ui.label('❌ 未检测到GPU No GPU detected').classes('text-xl text-red-400')
                            return
                        
                        with ui.row().classes('w-full items-center justify-between mb-3'):
                            ui.label(f'🖥️ GPU状态监控 GPU Monitor ({len(gpus)} devices)').classes('text-xl font-semibold text-slate-200')
                            with ui.row().classes('items-center gap-2'):
                                def toggle_auto():
                                    auto_refresh_enabled['value'] = not auto_refresh_enabled['value']
                                    if auto_refresh_enabled['value']:
                                        auto_refresh_timer['ref'] = ui.timer(3.0, refresh_gpu)
                                        ui.notify('✅ 自动刷新已开启 (3秒)', type='positive')
                                    else:
                                        if auto_refresh_timer['ref']:
                                            auto_refresh_timer['ref'].cancel()
                                        ui.notify('⏹️ 自动刷新已关闭', type='info')
                                
                                ui.button('⏱️ 自动刷新 Auto', on_click=toggle_auto).props(f'{"color=green" if auto_refresh_enabled["value"] else "outline"}')
                                ui.button('🔄 刷新 Refresh', on_click=refresh_gpu).props('outline')
                        
                        # 汇总信息
                        total_mem_used = sum(g['memory_used'] for g in gpus)
                        total_mem = sum(g['memory_total'] for g in gpus)
                        avg_util = sum(g['utilization'] for g in gpus) / len(gpus)
                        with ui.card().classes('w-full bg-slate-900/50 border border-slate-700 p-3 rounded-lg mb-2'):
                            with ui.row().classes('w-full justify-around'):
                                ui.label(f"📊 总显存 Total: {total_mem_used}MB / {total_mem}MB ({total_mem_used/total_mem*100:.0f}%)").classes('text-base text-slate-300')
                                ui.label(f"⚡ 平均利用率 Avg Util: {avg_util:.0f}%").classes('text-base text-slate-300')
                        
                        with ui.row().classes('w-full gap-4 flex-wrap'):
                            for gpu in gpus:
                                with ui.card().classes('w-[420px] bg-slate-800/70 border border-slate-700 p-5 rounded-lg'):
                                    with ui.row().classes('items-center justify-between mb-3'):
                                        ui.label(f"GPU {gpu['index']}").classes('text-lg font-semibold text-slate-200')
                                        temp_color = 'green' if gpu['temperature'] < 60 else ('yellow' if gpu['temperature'] < 80 else 'red')
                                        ui.badge(f"🌡️ {gpu['temperature']}°C", color=temp_color)
                                    
                                    ui.label(gpu['name']).classes('text-base text-slate-400 mb-3')
                                    
                                    # Memory
                                    mem_pct = gpu['memory_used'] / gpu['memory_total'] * 100 if gpu['memory_total'] > 0 else 0
                                    ui.label(f"显存 Memory: {gpu['memory_used']}MB / {gpu['memory_total']}MB ({mem_pct:.0f}%)").classes('text-sm text-slate-400')
                                    ui.linear_progress(value=mem_pct/100, show_value=False).classes('w-full').props(f'color={"green" if mem_pct < 70 else ("yellow" if mem_pct < 90 else "red")}')
                                    
                                    # Utilization
                                    ui.label(f"利用率 Utilization: {gpu['utilization']}%").classes('text-sm text-slate-400 mt-2')
                                    ui.linear_progress(value=gpu['utilization']/100, show_value=False).classes('w-full').props(f'color={"green" if gpu["utilization"] < 70 else ("yellow" if gpu["utilization"] < 90 else "red")}')
                                    
                                    # Power
                                    if gpu['power_limit'] > 0:
                                        ui.label(f"功耗 Power: {gpu['power_draw']:.0f}W / {gpu['power_limit']:.0f}W").classes('text-sm text-slate-400 mt-2')
                                        ui.linear_progress(value=gpu['power_draw']/gpu['power_limit'], show_value=False).classes('w-full').props('color=blue')
                
                refresh_gpu()
    
    # 底部
    with ui.row().classes('w-full justify-center mt-3'):
        ui.label('Astribot Training Platform v1.3 · LeRobot · Multi-GPU Support').classes('text-slate-600 text-xs')


# ============================================================================
# 入口
# ============================================================================

if __name__ in {"__main__", "__mp_main__"}:
    create_app()
    ui.run(
        host=CONFIG.get("ui", {}).get("server_name", "0.0.0.0"),
        port=CONFIG.get("ui", {}).get("server_port", 7860),
        title="Astribot Training Platform",
        dark=True,
        reload=False,
    )
