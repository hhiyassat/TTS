import os
import torch
import torch.onnx
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.fastpitch import FastPitch
from vocoder import load_hifigan
from utils import get_basic_config


class FastPitchONNXWrapper(torch.nn.Module):
    def __init__(self, model: FastPitch):
        super().__init__()
        self.model = model
    
    def forward(self, inputs: torch.Tensor, pace: torch.Tensor, speaker: torch.Tensor) -> torch.Tensor:
        mel_out, _, _, _, _ = self.model.infer(inputs, pace=pace.item(), speaker=speaker.item())
        return mel_out


class FastPitchEncoderONNX(torch.nn.Module):
    def __init__(self, model: FastPitch):
        super().__init__()
        self.encoder = model.encoder
        self.duration_predictor = model.duration_predictor
        self.pitch_predictor = model.pitch_predictor
        self.energy_predictor = getattr(model, 'energy_predictor', None)
        self.pitch_emb = model.pitch_emb
        self.energy_emb = getattr(model, 'energy_emb', None)
        self.speaker_emb = model.speaker_emb
        self.speaker_emb_weight = model.speaker_emb_weight
    
    def forward(self, inputs: torch.Tensor, speaker_id: torch.Tensor) -> torch.Tensor:
        batch_size = inputs.size(0)
        
        if self.speaker_emb is None:
            spk_emb = 0
        else:
            speaker = speaker_id.expand(batch_size).long()
            spk_emb = self.speaker_emb(speaker).unsqueeze(1)
            spk_emb = spk_emb * self.speaker_emb_weight
        
        enc_out, enc_mask = self.encoder(inputs, conditioning=spk_emb)
        log_dur_pred = self.duration_predictor(enc_out, enc_mask).squeeze(-1)
        dur_pred = torch.clamp(torch.exp(log_dur_pred) - 1, 0, 75)
        pitch_pred = self.pitch_predictor(enc_out, enc_mask).permute(0, 2, 1)
        pitch_emb = self.pitch_emb(pitch_pred).transpose(1, 2)
        enc_out = enc_out + pitch_emb
        
        if self.energy_predictor is not None:
            energy_pred = self.energy_predictor(enc_out, enc_mask).squeeze(-1)
            energy_log = torch.log(1.0 + energy_pred.unsqueeze(1))
            energy_emb = self.energy_emb(energy_log).transpose(1, 2)
            enc_out = enc_out + energy_emb
        
        return enc_out, dur_pred, pitch_pred


class FastPitchDecoderONNX(torch.nn.Module):
    def __init__(self, model: FastPitch):
        super().__init__()
        self.decoder = model.decoder
        self.proj = model.proj
    
    def forward(self, enc_rep: torch.Tensor, dec_lens: torch.Tensor) -> torch.Tensor:
        dec_out, dec_mask = self.decoder(enc_rep, dec_lens)
        mel_out = self.proj(dec_out)
        return mel_out.permute(0, 2, 1)


class ONNXConverter:
    def __init__(self, model_path: str, vocoder_sd: Optional[str] = None, 
                 vocoder_config: Optional[str] = None):
        self.model_path = model_path
        self.vocoder_sd = vocoder_sd
        self.vocoder_config = vocoder_config
        self.device = torch.device('cpu')
    
    def load_model(self) -> FastPitch:
        state_dicts = torch.load(self.model_path, map_location='cpu')
        model = FastPitch(self.model_path, arabic_in=True, vowelizer=None)
        model.load_state_dict(state_dicts['model'], strict=False)
        model = model.to(self.device)
        model.eval()
        return model
    
    def export_encoder(self, output_path: str, opset_version: int = 14) -> None:
        model = self.load_model()
        encoder_model = FastPitchEncoderONNX(model)
        encoder_model.eval()
        
        dummy_input = torch.randint(0, 148, (1, 50), dtype=torch.long)
        dummy_speaker = torch.tensor([0], dtype=torch.long)
        
        with torch.no_grad():
            torch.onnx.export(
                encoder_model,
                (dummy_input, dummy_speaker),
                output_path,
                input_names=['inputs', 'speaker_id'],
                output_names=['enc_out', 'dur_pred', 'pitch_pred'],
                dynamic_axes={
                    'inputs': {0: 'batch', 1: 'seq_len'},
                    'speaker_id': {0: 'batch'},
                    'enc_out': {0: 'batch', 1: 'seq_len'},
                    'dur_pred': {0: 'batch', 1: 'seq_len'},
                    'pitch_pred': {0: 'batch', 1: 'seq_len'},
                },
                opset_version=opset_version,
                do_constant_folding=True,
                verbose=False
            )
        print(f"Encoder exported to: {output_path}")
    
    def export_decoder(self, output_path: str, opset_version: int = 14) -> None:
        model = self.load_model()
        decoder_model = FastPitchDecoderONNX(model)
        decoder_model.eval()
        
        encoder_output_size = model.encoder.d_model
        dummy_enc_rep = torch.randn(1, 200, encoder_output_size)
        dummy_dec_lens = torch.tensor([200], dtype=torch.long)
        
        with torch.no_grad():
            torch.onnx.export(
                decoder_model,
                (dummy_enc_rep, dummy_dec_lens),
                output_path,
                input_names=['enc_rep', 'dec_lens'],
                output_names=['mel_out'],
                dynamic_axes={
                    'enc_rep': {0: 'batch', 1: 'mel_len'},
                    'dec_lens': {0: 'batch'},
                    'mel_out': {0: 'batch', 2: 'mel_len'},
                },
                opset_version=opset_version,
                do_constant_folding=True,
                verbose=False
            )
        print(f"Decoder exported to: {output_path}")
    
    def export_vocoder(self, output_path: str, opset_version: int = 14) -> None:
        if self.vocoder_sd is None or self.vocoder_config is None:
            config = get_basic_config()
            vocoder_sd = config.vocoder_state_path
            vocoder_config = config.vocoder_config_path
        else:
            vocoder_sd = self.vocoder_sd
            vocoder_config = self.vocoder_config
        
        vocoder = load_hifigan(vocoder_sd, vocoder_config)
        vocoder = vocoder.to(self.device)
        vocoder.eval()
        
        dummy_mel = torch.randn(1, 80, 200)
        
        with torch.no_grad():
            torch.onnx.export(
                vocoder,
                dummy_mel,
                output_path,
                input_names=['mel'],
                output_names=['audio'],
                dynamic_axes={
                    'mel': {0: 'batch', 2: 'time'},
                    'audio': {0: 'batch', 1: 'time'},
                },
                opset_version=opset_version,
                do_constant_folding=True,
                verbose=False
            )
        print(f"Vocoder exported to: {output_path}")
    
    def export_all(self, output_dir: str = 'onnx_models', opset_version: int = 14) -> None:
        os.makedirs(output_dir, exist_ok=True)
        
        encoder_path = os.path.join(output_dir, 'fastpitch_encoder.onnx')
        decoder_path = os.path.join(output_dir, 'fastpitch_decoder.onnx')
        vocoder_path = os.path.join(output_dir, 'hifigan_vocoder.onnx')
        
        print("Exporting encoder...")
        self.export_encoder(encoder_path, opset_version)
        
        print("Exporting decoder...")
        self.export_decoder(decoder_path, opset_version)
        
        print("Exporting vocoder...")
        self.export_vocoder(vocoder_path, opset_version)
        
        print(f"\nAll models exported to: {output_dir}/")
