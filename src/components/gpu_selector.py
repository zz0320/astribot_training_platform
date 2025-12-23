"""
GPU 可视化选择器组件
支持显示 GPU 状态、勾选选择、自动计算模式
"""

from typing import Callable, List, Optional
from nicegui import ui

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False

class GPUSelector:
    """GPU 可视化选择器"""
    
    def __init__(self, on_change: Callable[[List[int]], None] = None):
        self.on_change = on_change
        self.gpu_cards = []  # 存储 GPU 卡片的 checkbox 引用
        self.gpu_info = []   # 存储 GPU 信息
        self.container = None
        self.summary_label = None
        self.selected_gpus: List[int] = []
        
    def get_gpu_info(self) -> List[dict]:
        """获取所有 GPU 信息"""
        gpus = []
        
        if not HAS_PYNVML:
            # 没有 pynvml，尝试使用 nvidia-smi
            return self._get_gpu_info_from_smi()
        
        try:
            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()
            
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode('utf-8')
                
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                mem_used_gb = mem_info.used / (1024**3)
                mem_total_gb = mem_info.total / (1024**3)
                mem_free_gb = mem_info.free / (1024**3)
                mem_percent = (mem_info.used / mem_info.total) * 100
                
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_util = util.gpu
                except:
                    gpu_util = 0
                
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                except:
                    temp = 0
                
                # 判断是否空闲（空闲显存 > 20GB）
                is_free = mem_free_gb > 20
                
                gpus.append({
                    'index': i,
                    'name': name,
                    'mem_used': mem_used_gb,
                    'mem_total': mem_total_gb,
                    'mem_free': mem_free_gb,
                    'mem_percent': mem_percent,
                    'gpu_util': gpu_util,
                    'temperature': temp,
                    'is_free': is_free,
                })
            
            pynvml.nvmlShutdown()
        except Exception as e:
            print(f"GPU info error: {e}")
            return self._get_gpu_info_from_smi()
        
        return gpus
    
    def _get_gpu_info_from_smi(self) -> List[dict]:
        """通过 nvidia-smi 获取 GPU 信息（备用方案）"""
        import subprocess
        gpus = []
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            for line in result.stdout.strip().split('\n'):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 7:
                    idx = int(parts[0])
                    mem_used = float(parts[2]) / 1024  # MiB to GiB
                    mem_total = float(parts[3]) / 1024
                    mem_free = float(parts[4]) / 1024
                    gpus.append({
                        'index': idx,
                        'name': parts[1],
                        'mem_used': mem_used,
                        'mem_total': mem_total,
                        'mem_free': mem_free,
                        'mem_percent': (mem_used / mem_total * 100) if mem_total > 0 else 0,
                        'gpu_util': int(parts[5]) if parts[5].isdigit() else 0,
                        'temperature': int(parts[6]) if parts[6].isdigit() else 0,
                        'is_free': mem_free > 20,
                    })
        except Exception as e:
            print(f"nvidia-smi error: {e}")
        return gpus
    
    def render(self) -> None:
        """渲染 GPU 选择器"""
        with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-3 rounded-lg'):
            with ui.row().classes('w-full items-center justify-between mb-2'):
                ui.label('🖥️ GPU 选择').classes('text-base font-semibold text-emerald-400')
                ui.button(icon='refresh', on_click=self.refresh).props('flat dense round size=sm').tooltip('刷新 GPU 状态')
            
            self.summary_label = ui.label('').classes('text-sm text-slate-400 mb-2')
            self.container = ui.column().classes('w-full gap-2')
            self.refresh()
    
    def refresh(self) -> None:
        """刷新 GPU 状态"""
        self.gpu_info = self.get_gpu_info()
        self.gpu_cards = []
        
        if self.container:
            self.container.clear()
            
            with self.container:
                if not self.gpu_info:
                    ui.label('⚠️ 未检测到 GPU').classes('text-yellow-400 text-sm')
                    return
                
                # GPU 网格布局
                with ui.row().classes('w-full gap-2 flex-wrap'):
                    for gpu in self.gpu_info:
                        self._render_gpu_card(gpu)
        
        self._update_summary()
    
    def _render_gpu_card(self, gpu: dict) -> None:
        """渲染单个 GPU 卡片"""
        idx = gpu['index']
        is_selected = idx in self.selected_gpus
        is_free = gpu['is_free']
        
        # 颜色状态
        if not is_free:
            border_color = 'border-red-500/50'
            bg_color = 'bg-red-900/20'
            status_icon = '🔴'
        elif is_selected:
            border_color = 'border-emerald-500'
            bg_color = 'bg-emerald-900/30'
            status_icon = '✅'
        else:
            border_color = 'border-slate-600'
            bg_color = 'bg-slate-800/50'
            status_icon = '⚪'
        
        with ui.card().classes(f'w-44 {bg_color} border {border_color} p-2 rounded-lg cursor-pointer hover:border-emerald-400 transition-all').on('click', lambda _, i=idx: self._toggle_gpu(i)):
            with ui.row().classes('w-full items-center justify-between'):
                # GPU 编号和选择状态
                with ui.row().classes('items-center gap-1'):
                    ui.label(status_icon).classes('text-sm')
                    ui.label(f'GPU {idx}').classes('text-sm font-bold text-white')
                
                # 温度
                temp = gpu['temperature']
                temp_color = 'text-green-400' if temp < 60 else ('text-yellow-400' if temp < 80 else 'text-red-400')
                ui.label(f'{temp}°C').classes(f'text-xs {temp_color}')
            
            # GPU 名称（简化）
            name = gpu['name'].replace('NVIDIA ', '').replace('GeForce ', '')
            ui.label(name).classes('text-xs text-slate-400 truncate w-full')
            
            # 显存条
            mem_percent = gpu['mem_percent']
            with ui.row().classes('w-full h-2 bg-slate-700 rounded-full overflow-hidden mt-1'):
                bar_color = 'bg-green-500' if mem_percent < 50 else ('bg-yellow-500' if mem_percent < 80 else 'bg-red-500')
                ui.element('div').classes(f'{bar_color} h-full').style(f'width: {mem_percent}%')
            
            # 显存数值
            with ui.row().classes('w-full justify-between mt-1'):
                ui.label(f'{gpu["mem_used"]:.1f}G / {gpu["mem_total"]:.0f}G').classes('text-xs text-slate-400')
                ui.label(f'{gpu["mem_free"]:.1f}G 可用').classes('text-xs text-green-400' if is_free else 'text-xs text-red-400')
    
    def _toggle_gpu(self, idx: int) -> None:
        """切换 GPU 选择状态"""
        gpu = next((g for g in self.gpu_info if g['index'] == idx), None)
        if not gpu:
            return
        
        # 如果 GPU 不空闲，警告但仍允许选择
        if not gpu['is_free']:
            ui.notify(f'⚠️ GPU {idx} 显存不足，可能导致 OOM', type='warning')
        
        if idx in self.selected_gpus:
            self.selected_gpus.remove(idx)
        else:
            self.selected_gpus.append(idx)
        
        self.selected_gpus.sort()
        self._update_summary()
        self.refresh()
        
        if self.on_change:
            self.on_change(self.selected_gpus)
    
    def _update_summary(self) -> None:
        """更新摘要信息"""
        if not self.summary_label:
            return
        
        num_selected = len(self.selected_gpus)
        total_gpus = len(self.gpu_info)
        free_gpus = len([g for g in self.gpu_info if g['is_free']])
        
        if num_selected == 0:
            self.summary_label.text = f'💡 共 {total_gpus} 张卡，{free_gpus} 张空闲 | 请点击选择要使用的 GPU'
            self.summary_label.classes('text-sm text-slate-400 mb-2', remove='text-emerald-400')
        elif num_selected == 1:
            self.summary_label.text = f'✅ 已选择 GPU {self.selected_gpus[0]} (单卡模式)'
            self.summary_label.classes('text-sm text-emerald-400 mb-2', remove='text-slate-400')
        else:
            gpus_str = ', '.join(map(str, self.selected_gpus))
            self.summary_label.text = f'✅ 已选择 GPU [{gpus_str}] ({num_selected}卡并行)'
            self.summary_label.classes('text-sm text-emerald-400 mb-2', remove='text-slate-400')
    
    def get_selected(self) -> List[int]:
        """获取选中的 GPU 列表"""
        return self.selected_gpus.copy()
    
    def set_selected(self, gpus: List[int]) -> None:
        """设置选中的 GPU"""
        self.selected_gpus = sorted(gpus)
        self.refresh()
    
    def is_multi_gpu(self) -> bool:
        """是否多卡模式"""
        return len(self.selected_gpus) > 1
    
    def get_device_str(self) -> str:
        """获取设备字符串（用于单卡模式）"""
        if not self.selected_gpus:
            return 'cuda'
        return f'cuda:{self.selected_gpus[0]}'
    
    def get_num_gpus(self) -> int:
        """获取 GPU 数量"""
        return len(self.selected_gpus)
    
    def auto_select_free(self, count: int = 1) -> None:
        """自动选择空闲的 GPU"""
        free_gpus = [g['index'] for g in self.gpu_info if g['is_free']]
        self.selected_gpus = free_gpus[:count]
        self.refresh()
        if self.on_change:
            self.on_change(self.selected_gpus)

