"""
训练任务管理组件
每个任务独立视图、完整日志、独立控制
"""

import threading
import queue
from typing import Callable, Dict, Any, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
from nicegui import ui

@dataclass
class TrainingTask:
    """训练任务数据"""
    id: str
    policy: str
    dataset: str
    output_dir: str
    created: str
    status: str = 'pending'  # pending, running, completed, failed, stopped
    log: str = ''
    log_queue: queue.Queue = field(default_factory=queue.Queue)
    thread: threading.Thread = None
    params: Dict[str, Any] = field(default_factory=dict)


class TaskManager:
    """训练任务管理器"""
    
    def __init__(self, start_training_func: Callable):
        self.start_training = start_training_func
        self.tasks: Dict[str, TrainingTask] = {}
        self.current_task_id: Optional[str] = None
        
        # UI 组件引用
        self.task_list_container = None
        self.task_detail_container = None
        self.log_area = None
        self.status_summary = None
        
    def render(self) -> None:
        """渲染任务管理界面"""
        with ui.card().classes('w-full h-full bg-slate-800/70 border border-slate-700 rounded-lg overflow-hidden'):
            # 标题栏
            with ui.row().classes('w-full items-center justify-between p-3 bg-slate-900/50 border-b border-slate-700'):
                ui.label('📋 训练任务管理').classes('text-lg font-bold text-white')
                self.status_summary = ui.label('').classes('text-sm text-slate-400')
            
            # 主体区域：任务列表 + 详情
            with ui.splitter(value=30).classes('w-full h-96') as splitter:
                splitter.classes('bg-transparent')
                
                # 左侧：任务列表
                with splitter.before:
                    with ui.column().classes('w-full h-full'):
                        self.task_list_container = ui.scroll_area().classes('w-full flex-1')
                        self._render_task_list()
                
                # 右侧：任务详情
                with splitter.after:
                    self.task_detail_container = ui.column().classes('w-full h-full p-2')
                    self._render_task_detail()
        
        self._update_summary()
    
    def _render_task_list(self) -> None:
        """渲染任务列表"""
        self.task_list_container.clear()
        
        with self.task_list_container:
            with ui.column().classes('w-full gap-1 p-2'):
                if not self.tasks:
                    ui.label('暂无任务').classes('text-sm text-slate-500 py-4 text-center')
                    ui.label('点击「新建训练」开始').classes('text-xs text-slate-600 text-center')
                else:
                    # 按创建时间倒序
                    sorted_tasks = sorted(self.tasks.values(), key=lambda t: t.created, reverse=True)
                    for task in sorted_tasks:
                        self._render_task_item(task)
    
    def _render_task_item(self, task: TrainingTask) -> None:
        """渲染单个任务项"""
        is_selected = task.id == self.current_task_id
        
        # 状态颜色和图标
        status_config = {
            'pending': ('⏳', 'text-slate-400', 'border-slate-600'),
            'running': ('🔄', 'text-green-400', 'border-green-500'),
            'completed': ('✅', 'text-blue-400', 'border-blue-500'),
            'failed': ('❌', 'text-red-400', 'border-red-500'),
            'stopped': ('⏹️', 'text-yellow-400', 'border-yellow-500'),
        }
        icon, text_color, border_color = status_config.get(task.status, ('❓', 'text-slate-400', 'border-slate-600'))
        
        bg_class = 'bg-emerald-900/30' if is_selected else 'bg-slate-800/50 hover:bg-slate-700/50'
        border_class = 'border-emerald-500' if is_selected else border_color
        
        with ui.card().classes(f'w-full {bg_class} border {border_class} p-2 rounded cursor-pointer transition-all').on('click', lambda _, tid=task.id: self._select_task(tid)):
            with ui.row().classes('w-full items-center gap-2'):
                ui.label(icon).classes('text-sm')
                with ui.column().classes('flex-1 gap-0'):
                    ui.label(f'#{task.id}').classes(f'text-sm font-bold {text_color}')
                    ui.label(task.policy).classes('text-xs text-slate-400')
                ui.label(task.created.split(' ')[1] if ' ' in task.created else task.created).classes('text-xs text-slate-500')
    
    def _render_task_detail(self) -> None:
        """渲染任务详情"""
        self.task_detail_container.clear()
        
        with self.task_detail_container:
            if not self.current_task_id or self.current_task_id not in self.tasks:
                with ui.column().classes('w-full h-full items-center justify-center'):
                    ui.label('📭 选择一个任务查看详情').classes('text-slate-500')
                return
            
            task = self.tasks[self.current_task_id]
            
            # 任务信息头
            with ui.row().classes('w-full items-center gap-2 mb-2'):
                status_icons = {'pending': '⏳', 'running': '🔄', 'completed': '✅', 'failed': '❌', 'stopped': '⏹️'}
                ui.label(f'{status_icons.get(task.status, "❓")} 任务 #{task.id}').classes('text-base font-bold text-white')
                ui.badge(task.status.upper(), color={
                    'pending': 'grey',
                    'running': 'green',
                    'completed': 'blue',
                    'failed': 'red',
                    'stopped': 'yellow',
                }.get(task.status, 'grey'))
                ui.element('div').classes('flex-1')
                
                # 控制按钮
                if task.status == 'running':
                    ui.button('停止', icon='stop', on_click=lambda: self._stop_task(task.id)).props('color=red dense size=sm')
                elif task.status in ['completed', 'failed', 'stopped']:
                    ui.button('清除', icon='delete', on_click=lambda: self._remove_task(task.id)).props('flat dense size=sm')
            
            # 任务参数摘要
            with ui.row().classes('w-full gap-4 text-xs text-slate-400 mb-2'):
                ui.label(f'📦 {task.policy}')
                ui.label(f'📁 {task.dataset}')
                ui.label(f'🕐 {task.created}')
            
            # 日志区域
            with ui.card().classes('w-full flex-1 bg-slate-900/50 border border-slate-700 p-0 rounded overflow-hidden'):
                ui.label('📜 训练日志').classes('text-xs text-slate-500 px-2 pt-2')
                self.log_area = ui.textarea(value=task.log).classes('w-full h-64 font-mono text-xs').props('readonly dense borderless dark')
    
    def _select_task(self, task_id: str) -> None:
        """选择任务"""
        self.current_task_id = task_id
        self._render_task_list()
        self._render_task_detail()
    
    def _stop_task(self, task_id: str) -> None:
        """停止任务"""
        from src.train import stop_training
        result = stop_training(task_id)
        
        if task_id in self.tasks:
            self.tasks[task_id].status = 'stopped'
            self.tasks[task_id].log += f'\n\n⏹️ {result}'
        
        self._render_task_list()
        self._render_task_detail()
        self._update_summary()
        ui.notify(f'⏹️ 任务 #{task_id} 已停止', type='info')
    
    def _remove_task(self, task_id: str) -> None:
        """移除任务"""
        if task_id in self.tasks:
            del self.tasks[task_id]
        
        if self.current_task_id == task_id:
            self.current_task_id = None
        
        self._render_task_list()
        self._render_task_detail()
        self._update_summary()
    
    def _update_summary(self) -> None:
        """更新状态摘要"""
        if not self.status_summary:
            return
        
        running = len([t for t in self.tasks.values() if t.status == 'running'])
        total = len(self.tasks)
        
        if running > 0:
            self.status_summary.text = f'🟢 {running} 个任务运行中 | 共 {total} 个任务'
        else:
            self.status_summary.text = f'⚪ 共 {total} 个任务'
    
    def create_task(self, params: Dict[str, Any]) -> str:
        """创建新任务"""
        # 生成任务 ID
        task_id = datetime.now().strftime("%H%M%S")
        
        task = TrainingTask(
            id=task_id,
            policy=params.get('policy_type', 'unknown'),
            dataset=params.get('repo_id', 'unknown'),
            output_dir=params.get('output_dir', ''),
            created=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            status='running',
            params=params,
        )
        
        self.tasks[task_id] = task
        self.current_task_id = task_id
        
        # 启动后台训练线程
        def run_training():
            try:
                for line in self.start_training(**params):
                    task.log_queue.put(line)
                    task.log += line + '\n'
                task.log_queue.put(None)
                
                # 检查最后一行判断成功/失败
                if '❌' in task.log.split('\n')[-3:-1]:
                    task.status = 'failed'
                else:
                    task.status = 'completed'
            except Exception as e:
                task.log += f'\n❌ 异常: {e}'
                task.status = 'failed'
                task.log_queue.put(None)
        
        task.thread = threading.Thread(target=run_training, daemon=True)
        task.thread.start()
        
        # 启动日志轮询定时器
        async def poll_log():
            try:
                while True:
                    line = task.log_queue.get_nowait()
                    if line is None:
                        self._render_task_list()
                        self._render_task_detail()
                        self._update_summary()
                        return False
                    if self.log_area and self.current_task_id == task_id:
                        self.log_area.value = task.log
            except queue.Empty:
                pass
            return task.status == 'running'
        
        ui.timer(0.3, poll_log)
        
        self._render_task_list()
        self._render_task_detail()
        self._update_summary()
        
        return task_id
    
    def get_running_count(self) -> int:
        """获取运行中的任务数"""
        return len([t for t in self.tasks.values() if t.status == 'running'])

