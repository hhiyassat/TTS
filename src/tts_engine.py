import os
import torch
import torchaudio
from typing import Optional, Dict, Any
from models.fastpitch import FastPitch2Wave
from .config_loader import ConfigLoader
from .text_processor import TextProcessor


class TTSEngine:
    def __init__(self, config: ConfigLoader):
        self.config = config
        self.device = self._get_device()
        self.model = None
        self.text_processor = TextProcessor()
    
    def _get_device(self) -> torch.device:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_model(self, model_path: Optional[str] = None, 
                   vowelizer: Optional[str] = None) -> None:
        model_path = model_path or self.config.get_model_path()
        vocoder_sd, vocoder_config = self.config.get_vocoder_paths()
        
        try:
            self.model = FastPitch2Wave(
                model_sd_path=model_path,
                vocoder_sd=vocoder_sd,
                vocoder_config=vocoder_config,
                vowelizer=vowelizer
            )
        except (NotImplementedError, FileNotFoundError):
            if vowelizer:
                self.model = FastPitch2Wave(
                    model_sd_path=model_path,
                    vocoder_sd=vocoder_sd,
                    vocoder_config=vocoder_config,
                    vowelizer=None
                )
            else:
                raise
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def synthesize(self, text: str, output_path: str, 
                   speed: Optional[float] = None, 
                   denoise: Optional[float] = None,
                   speaker_id: Optional[int] = None, 
                   pitch_mul: float = 1.0,
                   pitch_add: float = 0.0, 
                   vowelizer: Optional[str] = None) -> Dict[str, Any]:
        if self.model is None:
            self.load_model(vowelizer=vowelizer)
        
        cleaned_text = self.text_processor.clean(text)
        params = self.config.get_inference_params()
        
        speed = speed if speed is not None else params['speed']
        denoise = denoise if denoise is not None else params['denoise']
        speaker_id = speaker_id if speaker_id is not None else params['speaker_id']
        sample_rate = params['sample_rate']
        
        wave = self.model.tts(
            text_input=cleaned_text,
            speed=speed,
            denoise=denoise,
            speaker_id=speaker_id,
            batch_size=1,
            vowelizer=vowelizer,
            pitch_mul=pitch_mul,
            pitch_add=pitch_add,
            return_mel=False
        )
        
        self._ensure_output_dir(output_path)
        torchaudio.save(output_path, wave.unsqueeze(0), sample_rate)
        
        return {
            'output_path': output_path,
            'text': cleaned_text,
            'duration': len(wave) / sample_rate,
            'sample_rate': sample_rate
        }
    
    def _ensure_output_dir(self, file_path: str) -> None:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
