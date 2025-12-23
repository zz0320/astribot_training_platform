"""
训练参数预设管理组件
支持保存、加载、删除参数配置
"""

import json
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional
from datetime import datetime
from nicegui import ui

PRESETS_DIR = Path(__file__).parent.parent.parent / "config" / "presets"

class PresetManager:
    """参数预设管理器"""
    
    def __init__(self, on_load: Callable[[Dict[str, Any]], None] = None):
        self.on_load = on_load
        self.presets_dir = PRESETS_DIR
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        self.container = None
        self.preset_select = None
        self.preset_name_input = None
        
    def get_presets(self) -> List[dict]:
        """获取所有预设"""
        presets = []
        for f in sorted(self.presets_dir.glob("*.json")):
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
                    presets.append({
                        'name': f.stem,
                        'path': str(f),
                        'policy': data.get('policy', '?'),
                        'created': data.get('_created', ''),
                        'description': data.get('_description', ''),
                    })
            except:
                pass
        return presets
    
    def save_preset(self, name: str, params: Dict[str, Any], description: str = '') -> bool:
        """保存预设"""
        try:
            # 添加元数据
            params['_created'] = datetime.now().strftime("%Y-%m-%d %H:%M")
            params['_description'] = description
            
            filepath = self.presets_dir / f"{name}.json"
            with open(filepath, 'w', encoding='utf-8') as fp:
                json.dump(params, fp, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"Save preset error: {e}")
            return False
    
    def load_preset(self, name: str) -> Optional[Dict[str, Any]]:
        """加载预设"""
        try:
            filepath = self.presets_dir / f"{name}.json"
            with open(filepath, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
                # 移除元数据
                data.pop('_created', None)
                data.pop('_description', None)
                return data
        except Exception as e:
            print(f"Load preset error: {e}")
            return None
    
    def delete_preset(self, name: str) -> bool:
        """删除预设"""
        try:
            filepath = self.presets_dir / f"{name}.json"
            filepath.unlink()
            return True
        except Exception as e:
            print(f"Delete preset error: {e}")
            return False
    
    def render(self, get_current_params: Callable[[], Dict[str, Any]]) -> None:
        """
        渲染预设管理器
        
        Args:
            get_current_params: 获取当前参数的回调函数
        """
        self.get_current_params = get_current_params
        
        with ui.card().classes('w-full bg-slate-800/70 border border-slate-700 p-3 rounded-lg'):
            with ui.row().classes('w-full items-center justify-between mb-2'):
                ui.label('💾 参数预设').classes('text-base font-semibold text-amber-400')
            
            with ui.row().classes('w-full gap-2 items-end'):
                # 预设选择下拉框
                with ui.column().classes('flex-1 gap-0'):
                    ui.label('选择预设').classes('text-xs text-slate-500')
                    self.preset_select = ui.select(
                        options=[],
                        value=None,
                        on_change=self._on_preset_selected
                    ).classes('w-full').props('dense')
                
                # 操作按钮
                ui.button(icon='download', on_click=self._load_selected).props('flat dense round color=blue').tooltip('加载预设')
                ui.button(icon='delete', on_click=self._delete_selected).props('flat dense round color=red').tooltip('删除预设')
                ui.button(icon='refresh', on_click=self._refresh_list).props('flat dense round').tooltip('刷新列表')
            
            ui.separator().classes('my-2')
            
            # 保存新预设
            with ui.row().classes('w-full gap-2 items-end'):
                with ui.column().classes('flex-1 gap-0'):
                    ui.label('保存当前配置').classes('text-xs text-slate-500')
                    self.preset_name_input = ui.input(placeholder='预设名称（如：act_default）').classes('w-full').props('dense')
                
                ui.button(icon='save', on_click=self._save_current).props('flat dense round color=green').tooltip('保存预设')
        
        self._refresh_list()
    
    def _refresh_list(self) -> None:
        """刷新预设列表"""
        presets = self.get_presets()
        options = {p['name']: f"{p['name']} ({p['policy']})" for p in presets}
        self.preset_select.options = options
        self.preset_select.update()
    
    def _on_preset_selected(self, e) -> None:
        """预设选择变化"""
        pass
    
    def _load_selected(self) -> None:
        """加载选中的预设"""
        name = self.preset_select.value
        if not name:
            ui.notify('请先选择一个预设', type='warning')
            return
        
        params = self.load_preset(name)
        if params:
            if self.on_load:
                self.on_load(params)
            ui.notify(f'✅ 已加载预设: {name}', type='positive')
        else:
            ui.notify(f'❌ 加载失败', type='negative')
    
    def _delete_selected(self) -> None:
        """删除选中的预设"""
        name = self.preset_select.value
        if not name:
            ui.notify('请先选择一个预设', type='warning')
            return
        
        async def confirm_delete():
            if self.delete_preset(name):
                ui.notify(f'✅ 已删除预设: {name}', type='positive')
                self._refresh_list()
                self.preset_select.value = None
            else:
                ui.notify(f'❌ 删除失败', type='negative')
            dialog.close()
        
        with ui.dialog() as dialog, ui.card():
            ui.label(f'确定要删除预设 "{name}" 吗？').classes('text-base')
            with ui.row().classes('w-full justify-end gap-2 mt-4'):
                ui.button('取消', on_click=dialog.close).props('flat')
                ui.button('删除', on_click=confirm_delete).props('color=red')
        dialog.open()
    
    def _save_current(self) -> None:
        """保存当前参数为预设"""
        name = self.preset_name_input.value.strip()
        if not name:
            ui.notify('请输入预设名称', type='warning')
            return
        
        # 检查名称合法性
        if not name.replace('_', '').replace('-', '').isalnum():
            ui.notify('预设名称只能包含字母、数字、下划线和横线', type='warning')
            return
        
        params = self.get_current_params()
        if self.save_preset(name, params):
            ui.notify(f'✅ 已保存预设: {name}', type='positive')
            self.preset_name_input.value = ''
            self._refresh_list()
        else:
            ui.notify(f'❌ 保存失败', type='negative')


# 内置预设模板
DEFAULT_PRESETS = {
    'act_default': {
        'policy': 'act',
        'steps': 100000,
        'batch_size': 8,
        'chunk_size': 100,
        'n_action_steps': 100,
        'n_obs_steps': 1,
        'dim_model': 256,
        'n_heads': 8,
        'n_encoder_layers': 4,
        'n_decoder_layers': 1,
        'vision_backbone': 'resnet18',
        'dropout': 0.1,
        'use_vae': False,
    },
    'act_vae': {
        'policy': 'act',
        'steps': 100000,
        'batch_size': 8,
        'chunk_size': 100,
        'use_vae': True,
        'latent_dim': 32,
        'kl_weight': 10.0,
    },
    'diffusion_default': {
        'policy': 'diffusion',
        'steps': 100000,
        'batch_size': 64,
        'horizon': 16,
        'n_action_steps': 8,
        'n_obs_steps': 2,
        'noise_scheduler_type': 'DDPM',
        'num_train_timesteps': 100,
        'num_inference_steps': 10,
    },
    'pi0_default': {
        'policy': 'pi0',
        'steps': 50000,
        'batch_size': 4,
        'chunk_size': 50,
        'n_action_steps': 50,
        'num_inference_steps': 10,
        'dtype': 'bfloat16',
        'gradient_checkpointing': True,
    },
}


def init_default_presets():
    """初始化默认预设"""
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    for name, params in DEFAULT_PRESETS.items():
        filepath = PRESETS_DIR / f"{name}.json"
        if not filepath.exists():
            params['_created'] = datetime.now().strftime("%Y-%m-%d %H:%M")
            params['_description'] = 'Built-in preset'
            with open(filepath, 'w', encoding='utf-8') as fp:
                json.dump(params, fp, indent=2, ensure_ascii=False)

