import os
import yaml
from typing import Dict, Any


class ConfigLoader:
    def __init__(self, config_path: str = 'config/inference.yaml'):
        self.config_path = config_path
        self._config = self._load()
    
    def _load(self) -> Dict[str, Any]:
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {}
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)
    
    def get_model_path(self) -> str:
        return self.get('model_path', 'pretrained/fastpitch_ar_adv.pth')
    
    def get_vocoder_paths(self) -> tuple:
        return (
            self.get('vocoder_state_path'),
            self.get('vocoder_config_path')
        )
    
    def get_inference_params(self) -> Dict[str, Any]:
        return {
            'speed': self.get('default_speed', 1.0),
            'denoise': self.get('default_denoise', 0.005),
            'speaker_id': self.get('default_speaker_id', 0),
            'sample_rate': self.get('output_sample_rate', 22050)
        }

