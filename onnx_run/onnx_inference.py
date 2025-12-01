import os
import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from typing import Dict, Any
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.text_processor import TextProcessor
import text


class ONNXTTSEngine:
    def __init__(self, encoder_path: str, decoder_path: str, vocoder_path: str):
        self.encoder_session = ort.InferenceSession(encoder_path)
        self.decoder_session = ort.InferenceSession(decoder_path)
        self.vocoder_session = ort.InferenceSession(vocoder_path)
        self.text_processor = TextProcessor()
    
    def _text_to_tokens(self, text_input: str) -> torch.Tensor:
        tokens = text.arabic_to_tokens(text_input, append_space=False)
        token_ids = text.tokens_to_ids(tokens, None)
        return torch.LongTensor(token_ids).unsqueeze(0)
    
    def _regulate_length(self, dur_pred: np.ndarray, enc_out: np.ndarray, pace: float) -> tuple:
        if dur_pred.ndim == 1:
            dur_pred = dur_pred[np.newaxis, :]
        if enc_out.ndim == 2:
            enc_out = enc_out[np.newaxis, :, :]
        
        reps = (dur_pred / pace + 0.5).astype(np.int64)
        dec_lens = reps.sum(axis=1)
        max_len = int(dec_lens.max())
        
        reps_cumsum = np.cumsum(np.pad(reps, ((0, 0), (1, 0)), mode='constant'), axis=1)[:, None, :]
        range_ = np.arange(max_len)[None, :, None]
        mult = ((reps_cumsum[:, :, :-1] <= range_) & (reps_cumsum[:, :, 1:] > range_)).astype(np.float32)
        enc_rep = np.matmul(mult, enc_out)
        
        return enc_rep[0], dec_lens[0]
    
    def synthesize(self, text_input: str, output_path: str,
                   speed: float = 1.0, speaker_id: int = 0) -> Dict[str, Any]:
        cleaned_text = self.text_processor.clean(text_input)
        token_ids = self._text_to_tokens(cleaned_text)
        
        inputs_np = token_ids.numpy().astype(np.int64)
        
        input_names = [inp.name for inp in self.encoder_session.get_inputs()]
        input_feed = {'inputs': inputs_np}
        if 'speaker_id' in input_names:
            speaker_np = np.array([speaker_id], dtype=np.int64)
            input_feed['speaker_id'] = speaker_np
        
        encoder_outputs = self.encoder_session.run(None, input_feed)
        
        enc_out, dur_pred, pitch_pred = encoder_outputs
        
        enc_rep, dec_lens = self._regulate_length(dur_pred, enc_out, speed)
        dec_lens_np = np.array([dec_lens], dtype=np.int64)
        
        if enc_rep.ndim == 2:
            enc_rep = enc_rep[np.newaxis, :]
        
        decoder_outputs = self.decoder_session.run(
            None,
            {
                'enc_rep': enc_rep,
                'dec_lens': dec_lens_np
            }
        )
        
        mel_out = decoder_outputs[0]
        
        if mel_out.ndim == 3:
            mel_input = mel_out
        else:
            mel_input = mel_out[np.newaxis, :]
        
        vocoder_outputs = self.vocoder_session.run(
            None,
            {'mel': mel_input.astype(np.float32)}
        )
        
        audio = vocoder_outputs[0]
        if audio.ndim == 3:
            audio = audio[0, 0]
        elif audio.ndim == 2:
            audio = audio[0] if audio.shape[0] == 1 else audio[:, 0]
        
        audio_tensor = torch.from_numpy(audio).unsqueeze(0)
        
        self._ensure_output_dir(output_path)
        torchaudio.save(output_path, audio_tensor, 22050)
        
        return {
            'output_path': output_path,
            'text': cleaned_text,
            'duration': len(audio_tensor[0]) / 22050,
            'sample_rate': 22050
        }
    
    def _ensure_output_dir(self, file_path: str) -> None:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
