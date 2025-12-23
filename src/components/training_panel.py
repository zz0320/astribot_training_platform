"""
训练面板组件 - 完整的训练界面
包含 GPU 选择、参数预设、训练配置和任务管理
"""

import threading
import queue
from typing import Dict, Any, List, Callable
from pathlib import Path
from datetime import datetime
from nicegui import ui

from src.components.gpu_selector import GPUSelector
from src.components.preset_manager import PresetManager, init_default_presets
from src.train import (
    get_available_policies,
    start_training,
    stop_training,
    get_training_status,
    get_gpu_info,
    POLICY_PARAMS,
)
from src.data_convert import get_lerobot_datasets, get_dataset_info

# 策略配置
POLICY_CONFIGS = {
    'act': {'name': 'ACT', 'desc': 'Action Chunking Transformer'},
    'diffusion': {'name': 'Diffusion', 'desc': '扩散策略'},
    'pi0': {'name': 'Pi0', 'desc': 'Flow Matching VLA'},
    'pi05': {'name': 'Pi0.5', 'desc': 'Pi0 增强版'},
    'smolvla': {'name': 'SmolVLA', 'desc': '轻量级 VLA'},
    'groot': {'name': 'GR00T', 'desc': 'NVIDIA GR00T'},
    'vqbet': {'name': 'VQ-BeT', 'desc': '离散化 Transformer'},
    'tdmpc': {'name': 'TD-MPC', 'desc': '模型预测控制'},
    'sac': {'name': 'SAC', 'desc': 'Soft Actor-Critic'},
}


class TrainingPanel:
    """完整的训练面板"""
    
    def __init__(self, dataset_dir: str, output_dir: str):
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        
        # 组件实例
        self.gpu_selector = None
        self.preset_manager = None
        
        # 训练参数
        self.params = {}
        
        # 任务管理
        self.tasks: Dict[str, dict] = {}
        self.current_task_id = None
        
        # UI 引用
        self.task_list_container = None
        self.log_area = None
        self.policy_params_container = None
        
        # 初始化默认预设
        init_default_presets()
    
    def render(self) -> None:
        """渲染完整训练界面"""
        with ui.splitter(value=55).classes('w-full h-[calc(100vh-160px)]') as splitter:
            # ========== 左侧：配置面板 ==========
            with splitter.before:
                with ui.scroll_area().classes('w-full h-full pr-2'):
                    with ui.column().classes('w-full gap-3'):
                        # 1. GPU 选择器
                        self._render_gpu_selector()
                        
                        # 2. 数据集 + 策略选择
                        self._render_dataset_policy()
                        
                        # 3. 训练参数
                        self._render_training_params()
                        
                        # 4. 策略特定参数
                        self._render_policy_params()
                        
                        # 5. 参数预设
                        self._render_preset_manager()
                        
                        # 6. 高级选项
                        self._render_advanced_options()
            
            # ========== 右侧：任务管理 ==========
            with splitter.after:
                with ui.column().classes('w-full h-full pl-2 gap-2'):
                    self._render_task_manager()
    
    def _render_gpu_selector(self) -> None:
        """渲染 GPU 选择器"""
        self.gpu_selector = GPUSelector(on_change=self._on_gpu_change)
        self.gpu_selector.render()
    
    def _on_gpu_change(self, selected: List[int]) -> None:
        """GPU 选择变化回调"""
        pass  # GPU 选择由组件内部管理
    
    def _render_dataset_policy(self) -> None:
        """渲染数据集和策略选择"""
        with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-3 rounded-lg'):
            with ui.row().classes('w-full gap-4 items-start'):
                # 数据集
                with ui.column().classes('flex-1 gap-1'):
                    ui.label('📊 数据集 Dataset').classes('text-sm font-semibold text-blue-400')
                    self.params['ds_path_label'] = ui.label(f'📂 {self.dataset_dir}').classes('text-xs text-slate-500')
                    
                    datasets = get_lerobot_datasets(self.dataset_dir)
                    with ui.row().classes('w-full gap-1 items-center'):
                        self.params['dataset'] = ui.select(
                            options=[d['name'] for d in datasets],
                            value=datasets[0]['name'] if datasets else None,
                            on_change=self._update_dataset_info
                        ).classes('flex-1').props('dense')
                        ui.button(icon='folder_open', on_click=self._open_dataset_browser).props('flat dense round size=sm').tooltip('浏览')
                        ui.button(icon='refresh', on_click=self._refresh_datasets).props('flat dense round size=sm').tooltip('刷新')
                    
                    self.params['ds_info'] = ui.label('').classes('text-xs text-slate-500')
                    self._update_dataset_info()
                
                ui.separator().props('vertical').classes('h-20')
                
                # 策略
                with ui.column().classes('gap-1 w-40'):
                    ui.label('🧠 策略 Policy').classes('text-sm font-semibold text-purple-400')
                    self.params['policy'] = ui.select(
                        options=list(POLICY_CONFIGS.keys()),
                        value='act',
                        on_change=lambda: self._update_policy_params()
                    ).classes('w-full').props('dense')
                    self.params['policy_desc'] = ui.label(POLICY_CONFIGS['act']['desc']).classes('text-xs text-slate-500')
    
    def _update_dataset_info(self, e=None) -> None:
        """更新数据集信息"""
        ds_name = self.params['dataset'].value
        if ds_name:
            ds_path = f"{self.dataset_dir}/{ds_name}"
            info = get_dataset_info(ds_path)
            if info:
                self.params['ds_info'].set_text(f"📊 {info.get('total_episodes', '?')} episodes | {info.get('total_frames', '?')} frames")
            else:
                self.params['ds_info'].set_text('')
    
    def _refresh_datasets(self) -> None:
        """刷新数据集列表"""
        datasets = get_lerobot_datasets(self.dataset_dir)
        self.params['dataset'].options = [d['name'] for d in datasets]
        if datasets:
            self.params['dataset'].value = datasets[0]['name']
        ui.notify(f'发现 {len(datasets)} 个数据集', type='info')
        self._update_dataset_info()
    
    def _open_dataset_browser(self) -> None:
        """打开数据集目录浏览器"""
        from src.components.training_panel import FileBrowserDialog
        
        def on_select(path: str):
            self.dataset_dir = path
            self.params['ds_path_label'].set_text(f'📂 {path}')
            self._refresh_datasets()
        
        FileBrowserDialog(self.dataset_dir, on_select).open()
    
    def _render_training_params(self) -> None:
        """渲染训练参数"""
        with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-3 rounded-lg'):
            ui.label('⚙️ 训练参数 Training').classes('text-sm font-semibold text-amber-400 mb-2')
            
            with ui.row().classes('w-full gap-3 flex-wrap items-end'):
                self._param_input('steps', '步数', 100000, min=100, width='w-24')
                self._param_input('batch_size', '批次', 8, min=1, width='w-16')
                self._param_input('seed', '种子', 1000, min=0, width='w-20')
                self._param_input('num_workers', '进程', 4, min=0, width='w-16')
                self._param_input('save_freq', '保存频率', 5000, min=100, width='w-20')
                self._param_input('log_freq', '日志频率', 200, min=10, width='w-16')
            
            with ui.row().classes('w-full gap-2 items-end mt-2'):
                with ui.column().classes('flex-1 gap-0'):
                    ui.label('输出目录 Output').classes('text-xs text-slate-500')
                    with ui.row().classes('w-full gap-1'):
                        self.params['output_dir'] = ui.input(value=self.output_dir).classes('flex-1').props('dense')
                        ui.button(icon='create_new_folder', on_click=self._create_output_dir).props('flat dense round size=sm color=green').tooltip('创建目录')
    
    def _param_input(self, key: str, label: str, default: Any, min: int = None, max: int = None, width: str = 'w-20') -> None:
        """创建参数输入组件"""
        with ui.column().classes('gap-0'):
            ui.label(label).classes('text-xs text-slate-500')
            props = 'dense'
            self.params[key] = ui.number(value=default, min=min, max=max).classes(width).props(props)
    
    def _create_output_dir(self) -> None:
        """创建输出目录"""
        p = Path(self.params['output_dir'].value)
        try:
            p.mkdir(parents=True, exist_ok=True)
            ui.notify(f'✅ 目录已创建: {p}', type='positive')
        except Exception as e:
            ui.notify(f'❌ 创建失败: {e}', type='negative')
    
    def _render_policy_params(self) -> None:
        """渲染策略特定参数"""
        with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-3 rounded-lg'):
            ui.label('🎛️ 策略参数 Policy Config').classes('text-sm font-semibold text-violet-400 mb-2')
            self.policy_params_container = ui.column().classes('w-full')
            self._update_policy_params()
    
    def _update_policy_params(self) -> None:
        """更新策略参数界面"""
        policy = self.params['policy'].value
        
        # 更新描述
        if policy in POLICY_CONFIGS:
            self.params['policy_desc'].set_text(POLICY_CONFIGS[policy]['desc'])
        
        # 清空并重建参数
        self.policy_params_container.clear()
        
        with self.policy_params_container:
            if policy == 'act':
                with ui.row().classes('w-full gap-3 flex-wrap'):
                    self._policy_param('chunk_size', '块大小', 100, '动作序列长度')
                    self._policy_param('n_action_steps', '动作步', 100, '执行动作数')
                    self._policy_param('n_obs_steps', '观测步', 1, '历史帧数')
                    self._policy_param('dim_model', '维度', 256, '隐藏层维度')
                    self._policy_param('n_heads', '注意力头', 8)
                    self._policy_param('n_encoder_layers', '编码层', 4)
                    self._policy_param('n_decoder_layers', '解码层', 1)
                with ui.row().classes('w-full gap-3 mt-2 items-center'):
                    self.params['use_vae'] = ui.checkbox('VAE').classes('text-sm')
                    self._policy_param('latent_dim', '潜变量维度', 32)
                    self._policy_param('kl_weight', 'KL权重', 10.0)
            
            elif policy == 'diffusion':
                with ui.row().classes('w-full gap-3 flex-wrap'):
                    self._policy_param('horizon', '预测长度', 16)
                    self._policy_param('n_action_steps', '动作步', 8)
                    self._policy_param('n_obs_steps', '观测步', 2)
                    self._policy_param('num_train_timesteps', '训练步', 100)
                    self._policy_param('num_inference_steps', '推理步', 10)
            
            elif policy in ['pi0', 'pi05']:
                with ui.row().classes('w-full gap-3 flex-wrap'):
                    self._policy_param('chunk_size', '块大小', 50)
                    self._policy_param('n_action_steps', '动作步', 50)
                    self._policy_param('num_inference_steps', '推理步', 10)
                with ui.row().classes('w-full gap-3 mt-2 items-center'):
                    self.params['gradient_checkpointing'] = ui.checkbox('梯度检查点').classes('text-sm').tooltip('时间换显存')
            
            else:
                with ui.row().classes('w-full gap-3 flex-wrap'):
                    self._policy_param('chunk_size', '块大小', 100)
                    self._policy_param('n_action_steps', '动作步', 100)
    
    def _policy_param(self, key: str, label: str, default: Any, tooltip: str = None) -> None:
        """创建策略参数输入"""
        with ui.column().classes('gap-0'):
            lbl = ui.label(label).classes('text-xs text-slate-500')
            if tooltip:
                lbl.tooltip(tooltip)
            self.params[key] = ui.number(value=default).classes('w-20').props('dense')
    
    def _render_preset_manager(self) -> None:
        """渲染参数预设管理器"""
        self.preset_manager = PresetManager(on_load=self._load_preset)
        self.preset_manager.render(self._get_current_params)
    
    def _get_current_params(self) -> Dict[str, Any]:
        """获取当前所有参数"""
        result = {'policy': self.params['policy'].value}
        
        # 收集数值参数
        for key in ['steps', 'batch_size', 'seed', 'num_workers', 'save_freq', 'log_freq',
                    'chunk_size', 'n_action_steps', 'n_obs_steps', 'dim_model', 'n_heads',
                    'n_encoder_layers', 'n_decoder_layers', 'latent_dim', 'kl_weight',
                    'horizon', 'num_train_timesteps', 'num_inference_steps']:
            if key in self.params and hasattr(self.params[key], 'value'):
                result[key] = self.params[key].value
        
        # 收集布尔参数
        for key in ['use_vae', 'gradient_checkpointing', 'wandb_enable', 'resume']:
            if key in self.params and hasattr(self.params[key], 'value'):
                result[key] = self.params[key].value
        
        return result
    
    def _load_preset(self, params: Dict[str, Any]) -> None:
        """加载预设参数"""
        # 设置策略
        if 'policy' in params:
            self.params['policy'].value = params['policy']
            self._update_policy_params()
        
        # 设置其他参数
        for key, value in params.items():
            if key in self.params and hasattr(self.params[key], 'value'):
                self.params[key].value = value
    
    def _render_advanced_options(self) -> None:
        """渲染高级选项"""
        with ui.expansion('🔧 高级选项 Advanced', icon='settings').classes('w-full bg-slate-800/70 rounded-lg'):
            with ui.row().classes('w-full gap-3 p-2 items-center flex-wrap'):
                # 混合精度
                with ui.column().classes('gap-0'):
                    ui.label('精度 Precision').classes('text-xs text-slate-500')
                    self.params['mixed_precision'] = ui.select(
                        options=['no', 'fp16', 'bf16'], 
                        value='bf16'
                    ).classes('w-20').props('dense').tooltip('bf16 推荐，可节省显存')
                
                ui.separator().props('vertical').classes('h-8')
                
                # WandB
                self.params['wandb_enable'] = ui.checkbox('📊 WandB').classes('text-sm')
                self.params['wandb_project'] = ui.input(placeholder='项目名', value='astribot').classes('w-24').props('dense')
                
                ui.separator().props('vertical').classes('h-8')
                
                # Resume
                self.params['resume'] = ui.checkbox('🔄 续训').classes('text-sm')
                self.params['resume_path'] = ui.input(placeholder='检查点路径').classes('w-40').props('dense')
            
            with ui.row().classes('w-full p-2'):
                ui.label('📝 额外参数').classes('text-xs text-slate-500')
                self.params['extra_args'] = ui.input(placeholder='--policy.xxx=value').classes('flex-1').props('dense')
    
    def _render_task_manager(self) -> None:
        """渲染任务管理界面"""
        # 控制面板
        with ui.card().classes('w-full bg-gradient-to-r from-slate-800/90 to-slate-900/90 border border-slate-600 p-4 rounded-xl shadow-lg'):
            with ui.row().classes('w-full items-center justify-between mb-3'):
                with ui.row().classes('items-center gap-3'):
                    ui.icon('rocket_launch', size='md', color='pink-400')
                    ui.label('训练控制').classes('text-xl font-bold text-white')
                self.status_badge = ui.badge('⚪ 空闲', color='grey').classes('text-sm px-3 py-1')
            
            with ui.row().classes('w-full gap-3'):
                ui.button('📋 预览命令', on_click=self._preview_command).props('outline size=md').classes('flex-1')
                ui.button('🚀 启动训练', on_click=self._start_training).props('color=primary size=md unelevated').classes('flex-1')
                ui.button('⏹️ 停止全部', on_click=self._stop_all).props('color=red outline size=md').classes('flex-1')
        
        # 任务列表 - 更直观的卡片式布局
        with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-3 rounded-xl mt-3'):
            with ui.row().classes('w-full items-center justify-between mb-3'):
                with ui.row().classes('items-center gap-2'):
                    ui.icon('list_alt', size='sm', color='cyan-400')
                    ui.label('运行中的任务').classes('text-base font-semibold text-cyan-400')
                    self.task_count_badge = ui.badge('0', color='grey').classes('text-xs')
                ui.button(icon='refresh', on_click=self._refresh_tasks).props('flat dense round size=sm color=cyan')
            
            self.task_list_container = ui.scroll_area().classes('w-full max-h-48')
            with self.task_list_container:
                self.task_inner_container = ui.column().classes('w-full gap-2')
            self._refresh_tasks()
        
        # 日志区域 - 终端风格
        with ui.card().classes('w-full flex-1 bg-black border border-slate-700 rounded-xl mt-3 overflow-hidden'):
            # 终端标题栏（macOS 风格）
            with ui.row().classes('w-full items-center px-3 py-2 bg-gradient-to-r from-slate-800 to-slate-900 border-b border-slate-700'):
                # 窗口按钮
                with ui.row().classes('gap-1.5 mr-4'):
                    ui.element('div').classes('w-3 h-3 rounded-full bg-red-500 hover:bg-red-400 cursor-pointer')
                    ui.element('div').classes('w-3 h-3 rounded-full bg-yellow-500 hover:bg-yellow-400 cursor-pointer')
                    ui.element('div').classes('w-3 h-3 rounded-full bg-green-500 hover:bg-green-400 cursor-pointer')
                
                # 标题
                ui.label('训练日志').classes('text-sm font-medium text-slate-400 flex-1 text-center')
                self.log_task_badge = ui.badge('', color='cyan').classes('text-xs mr-2')
                
                # 操作按钮
                with ui.row().classes('gap-1'):
                    ui.button(icon='vertical_align_bottom', on_click=self._scroll_log_bottom).props('flat dense round size=xs color=grey').tooltip('滚动到底部')
                    ui.button(icon='content_copy', on_click=self._copy_log).props('flat dense round size=xs color=grey').tooltip('复制')
                    ui.button(icon='delete_sweep', on_click=self._clear_log).props('flat dense round size=xs color=grey').tooltip('清空')
            
            # 日志内容
            self.log_area = ui.textarea(
                value='💡 使用流程:\n\n  1️⃣  点击左侧 GPU 卡片选择显卡\n  2️⃣  选择数据集和策略类型\n  3️⃣  调整训练参数（或加载预设）\n  4️⃣  点击「启动训练」开始\n\n⚡ 支持同时运行多个训练任务\n\n───────────────────────────────────'
            ).classes('w-full h-64 font-mono text-sm text-green-400 border-0').props('readonly borderless dark input-class="bg-black p-4"').style('background: #0a0a0a; caret-color: transparent;')
            
            # 底部状态栏
            with ui.row().classes('w-full items-center justify-between px-3 py-1 bg-slate-900/80 border-t border-slate-800'):
                self.log_status = ui.label('就绪').classes('text-xs text-slate-500')
                self.log_line_count = ui.label('0 行').classes('text-xs text-slate-500')
    
    def _scroll_log_bottom(self) -> None:
        """滚动到底部"""
        ui.run_javascript('document.querySelector("textarea").scrollTop = document.querySelector("textarea").scrollHeight')
    
    def _copy_log(self) -> None:
        """复制日志到剪贴板"""
        import json
        text = json.dumps(self.log_area.value)
        ui.run_javascript(f'navigator.clipboard.writeText({text})')
        ui.notify('📋 已复制到剪贴板', type='positive')
    
    def _clear_log(self) -> None:
        """清空日志"""
        self.log_area.value = ''
        self.log_task_badge.text = ''
        self.log_line_count.text = '0 行'
        self.log_status.text = '就绪'
    
    def _update_log_status(self, status: str = None) -> None:
        """更新日志状态"""
        if status:
            self.log_status.text = status
        lines = len(self.log_area.value.split('\n'))
        self.log_line_count.text = f'{lines} 行'
    
    def _preview_command(self) -> None:
        """预览训练命令"""
        ds_name = self.params['dataset'].value
        if not ds_name:
            ui.notify('请先选择数据集', type='warning')
            return
        
        selected_gpus = self.gpu_selector.get_selected()
        if not selected_gpus:
            ui.notify('请先选择 GPU', type='warning')
            return
        
        policy = self.params['policy'].value
        is_multi = len(selected_gpus) > 1
        
        mixed_precision = self.params.get('mixed_precision', {})
        precision = mixed_precision.value if hasattr(mixed_precision, 'value') else 'bf16'
        
        if is_multi:
            cmd = f"CUDA_VISIBLE_DEVICES={','.join(map(str, selected_gpus))} \\\n"
            cmd += f"accelerate launch --multi_gpu --num_processes={len(selected_gpus)}"
            if precision != 'no':
                cmd += f" --mixed_precision={precision}"
            cmd += " \\\n  -m lerobot.scripts.lerobot_train"
        else:
            cmd = f"CUDA_VISIBLE_DEVICES={selected_gpus[0]} \\\n"
            cmd += "lerobot-train"
        
        cmd += f" \\\n  --dataset.repo_id=local/{ds_name}"
        cmd += f" \\\n  --dataset.root={self.dataset_dir}/{ds_name}"
        cmd += f" \\\n  --policy.type={policy}"
        cmd += f" \\\n  --steps={int(self.params['steps'].value)}"
        cmd += f" \\\n  --batch_size={int(self.params['batch_size'].value)}"
        cmd += f" \\\n  --save_freq={int(self.params['save_freq'].value)}"
        cmd += f" \\\n  --output_dir={self.params['output_dir'].value}"
        
        self.log_area.value = f"📋 训练命令预览:\n{'='*50}\n\n{cmd}\n\n{'='*50}\n可复制到终端执行"
    
    def _start_training(self) -> None:
        """启动训练"""
        ds_name = self.params['dataset'].value
        if not ds_name:
            ui.notify('请先选择数据集', type='warning')
            return
        
        selected_gpus = self.gpu_selector.get_selected()
        if not selected_gpus:
            ui.notify('请先选择 GPU', type='warning')
            return
        
        # 生成唯一任务 ID 和输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        task_id = timestamp[-6:]
        policy = self.params['policy'].value
        unique_output = f"{self.params['output_dir'].value}/{policy}_{timestamp}"
        
        # 构建训练参数
        is_multi = len(selected_gpus) > 1
        
        # 获取混合精度设置
        mixed_precision = self.params.get('mixed_precision', {})
        precision = mixed_precision.value if hasattr(mixed_precision, 'value') else 'bf16'
        
        train_params = {
            'dataset_path': f"{self.dataset_dir}/{ds_name}",
            'repo_id': f"local/{ds_name}",
            'policy_type': policy,
            'output_dir': unique_output,
            'steps': int(self.params['steps'].value),
            'batch_size': int(self.params['batch_size'].value),
            'num_workers': int(self.params['num_workers'].value),
            'save_freq': int(self.params['save_freq'].value),
            'log_freq': int(self.params['log_freq'].value),
            'seed': int(self.params['seed'].value),
            'device': f'cuda:{selected_gpus[0]}' if not is_multi else 'cuda',
            'wandb_enable': self.params.get('wandb_enable', {}).value if hasattr(self.params.get('wandb_enable', {}), 'value') else False,
            'wandb_project': self.params.get('wandb_project', {}).value if hasattr(self.params.get('wandb_project', {}), 'value') else 'astribot',
            'resume': self.params.get('resume', {}).value if hasattr(self.params.get('resume', {}), 'value') else False,
            'resume_path': self.params.get('resume_path', {}).value if hasattr(self.params.get('resume_path', {}), 'value') else None,
            'multi_gpu': is_multi,
            'num_gpus': len(selected_gpus),
            'mixed_precision': precision,
            'extra_args': self.params.get('extra_args', {}).value.split() if hasattr(self.params.get('extra_args', {}), 'value') and self.params['extra_args'].value else None,
            'selected_gpus': selected_gpus,  # 传递用户选择的 GPU 列表
        }
        
        # 创建任务记录
        self.tasks[task_id] = {
            'id': task_id,
            'policy': policy,
            'dataset': ds_name,
            'gpus': selected_gpus,
            'status': 'running',
            'log': '',
            'created': datetime.now().strftime("%H:%M:%S"),
        }
        
        self.current_task_id = task_id
        self.log_area.value = f"🚀 启动训练任务 #{task_id}\n📂 输出: {unique_output}\n🖥️ GPU: {selected_gpus}\n{'─'*50}\n"
        self.log_task_badge.text = f'#{task_id} {policy}'
        self.log_status.text = '运行中...'
        self._update_log_status()
        
        # 后台线程运行训练
        log_queue = queue.Queue()
        
        def run_training():
            for line in start_training(**train_params):
                log_queue.put(line)
                if task_id in self.tasks:
                    self.tasks[task_id]['log'] += line + '\n'
            log_queue.put(None)
            if task_id in self.tasks:
                if '❌' in self.tasks[task_id]['log']:
                    self.tasks[task_id]['status'] = 'failed'
                else:
                    self.tasks[task_id]['status'] = 'completed'
        
        thread = threading.Thread(target=run_training, daemon=True)
        thread.start()
        
        # 日志轮询
        async def poll_log():
            try:
                while True:
                    line = log_queue.get_nowait()
                    if line is None:
                        self._refresh_tasks()
                        self.log_status.text = '完成'
                        self._update_log_status()
                        return False
                    if self.current_task_id == task_id:
                        self.log_area.value += line + '\n'
                        self._update_log_status()
            except queue.Empty:
                pass
            return self.tasks.get(task_id, {}).get('status') == 'running'
        
        ui.timer(0.3, poll_log)
        ui.notify(f'✅ 训练任务 #{task_id} 已启动', type='positive')
        self._refresh_tasks()
    
    def _stop_all(self) -> None:
        """停止所有任务"""
        result = stop_training()
        self.log_area.value += f'\n⏹️ {result}\n'
        for task_id in self.tasks:
            if self.tasks[task_id]['status'] == 'running':
                self.tasks[task_id]['status'] = 'stopped'
        self._refresh_tasks()
    
    def _refresh_tasks(self) -> None:
        """刷新任务列表"""
        st = get_training_status()
        running_count = len([t for t in self.tasks.values() if t['status'] == 'running'])
        
        # 更新状态徽章
        if running_count > 0:
            self.status_badge.text = f"🟢 {running_count} 运行中"
            self.status_badge.props('color=green')
        else:
            self.status_badge.text = '⚪ 空闲'
            self.status_badge.props('color=grey')
        
        # 更新任务数量徽章
        self.task_count_badge.text = str(len(self.tasks))
        self.task_count_badge.props(f'color={"green" if running_count > 0 else "grey"}')
        
        # 更新任务列表
        self.task_inner_container.clear()
        
        with self.task_inner_container:
            if not self.tasks:
                with ui.column().classes('w-full items-center py-6'):
                    ui.icon('hourglass_empty', size='lg', color='slate-600')
                    ui.label('暂无训练任务').classes('text-sm text-slate-500 text-center')
                    ui.label('点击「启动训练」开始').classes('text-xs text-slate-600 text-center')
            else:
                for task_id, task in sorted(self.tasks.items(), key=lambda x: x[0], reverse=True):
                    self._render_task_item(task)
    
    def _render_task_item(self, task: dict) -> None:
        """渲染任务项 - 卡片式布局"""
        status_config = {
            'pending': ('⏳', 'grey', '等待中', 'bg-slate-700/50'),
            'running': ('🔄', 'green', '运行中', 'bg-green-900/30 border-green-500/50'),
            'completed': ('✅', 'blue', '已完成', 'bg-blue-900/30 border-blue-500/50'),
            'failed': ('❌', 'red', '失败', 'bg-red-900/30 border-red-500/50'),
            'stopped': ('⏹️', 'yellow', '已停止', 'bg-yellow-900/30 border-yellow-500/50'),
        }
        icon, color, status_text, bg_class = status_config.get(task['status'], ('❓', 'grey', '未知', 'bg-slate-700/50'))
        
        is_selected = task['id'] == self.current_task_id
        selected_class = 'ring-2 ring-cyan-400' if is_selected else ''
        
        with ui.card().classes(f'w-full {bg_class} border border-slate-600 p-3 rounded-lg cursor-pointer hover:brightness-110 transition-all {selected_class}').on('click', lambda _, tid=task['id']: self._select_task(tid)):
            # 第一行：状态和任务ID
            with ui.row().classes('w-full items-center justify-between'):
                with ui.row().classes('items-center gap-2'):
                    ui.label(icon).classes('text-lg')
                    ui.label(f'任务 #{task["id"]}').classes('text-base font-bold text-white')
                    ui.badge(status_text, color=color).classes('text-xs')
                
                # 运行中显示停止按钮
                if task['status'] == 'running':
                    def make_stop(tid):
                        def do_stop():
                            stop_training(tid)
                            if tid in self.tasks:
                                self.tasks[tid]['status'] = 'stopped'
                            try:
                                self._refresh_tasks()
                                ui.notify(f'⏹️ 任务 #{tid} 已停止', type='warning')
                            except RuntimeError:
                                pass  # UI 元素已删除，忽略
                        return do_stop
                    ui.button('停止', icon='stop', on_click=make_stop(task['id'])).props('color=red size=sm dense flat').classes('ml-2').style('pointer-events: auto;')
            
            # 第二行：详细信息
            with ui.row().classes('w-full gap-4 mt-2 text-sm'):
                with ui.row().classes('items-center gap-1'):
                    ui.icon('psychology', size='xs', color='purple-400')
                    ui.label(task['policy'].upper()).classes('text-purple-400 font-medium')
                
                with ui.row().classes('items-center gap-1'):
                    ui.icon('memory', size='xs', color='green-400')
                    ui.label(f"GPU {task['gpus']}").classes('text-green-400')
                
                with ui.row().classes('items-center gap-1'):
                    ui.icon('schedule', size='xs', color='slate-400')
                    ui.label(task['created']).classes('text-slate-400')
                
                with ui.row().classes('items-center gap-1'):
                    ui.icon('storage', size='xs', color='blue-400')
                    ui.label(task['dataset'][:20] + '...' if len(task['dataset']) > 20 else task['dataset']).classes('text-blue-400')
    
    def _select_task(self, task_id: str) -> None:
        """选择任务查看日志"""
        self.current_task_id = task_id
        if task_id in self.tasks:
            task = self.tasks[task_id]
            self.log_area.value = task['log'] or f'任务 #{task_id} 日志为空\n\n等待训练输出...'
            self.log_task_badge.text = f'#{task_id} {task["policy"]}'
            status_map = {'running': '运行中...', 'completed': '已完成', 'failed': '失败', 'stopped': '已停止'}
            self.log_status.text = status_map.get(task['status'], '未知')
            self._update_log_status()
        self._refresh_tasks()


class FileBrowserDialog:
    """文件浏览器对话框"""
    
    def __init__(self, initial_path: str, on_select: Callable[[str], None]):
        self.current_path = Path(initial_path)
        self.on_select = on_select
        self.dialog = None
        self.path_input = None
        self.folder_list = None
    
    def open(self) -> None:
        with ui.dialog().classes('w-[500px]') as self.dialog, ui.card().classes('w-full bg-slate-800 p-4'):
            ui.label('📂 选择目录').classes('text-lg font-semibold text-blue-400 mb-3')
            
            with ui.row().classes('w-full gap-2 mb-3'):
                ui.button(icon='arrow_upward', on_click=self._go_up).props('flat dense round')
                self.path_input = ui.input(value=str(self.current_path)).classes('flex-1').props('dense')
                ui.button(icon='refresh', on_click=self._refresh).props('flat dense round')
            
            self.folder_list = ui.scroll_area().classes('w-full h-64 bg-slate-900/50 rounded border border-slate-700')
            self._refresh()
            
            with ui.row().classes('w-full justify-end gap-2 mt-4'):
                ui.button('取消', on_click=self.dialog.close).props('flat')
                ui.button('确认', on_click=self._confirm).props('color=primary')
        
        self.dialog.open()
    
    def _refresh(self) -> None:
        self.folder_list.clear()
        with self.folder_list:
            try:
                dirs = sorted([d for d in self.current_path.iterdir() if d.is_dir() and not d.name.startswith('.')])
                for d in dirs[:50]:
                    with ui.row().classes('w-full items-center px-3 py-2 hover:bg-blue-600/30 cursor-pointer rounded').on('click', lambda _, p=d: self._enter(p)):
                        ui.icon('folder', color='amber-400')
                        ui.label(d.name).classes('text-slate-300 ml-2')
            except PermissionError:
                ui.label('⚠️ 无权限').classes('text-red-400 p-2')
    
    def _enter(self, path: Path) -> None:
        self.current_path = path
        self.path_input.value = str(path)
        self._refresh()
    
    def _go_up(self) -> None:
        if self.current_path.parent.exists():
            self._enter(self.current_path.parent)
    
    def _confirm(self) -> None:
        self.on_select(str(self.current_path))
        self.dialog.close()

