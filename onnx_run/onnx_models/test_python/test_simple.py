#!/usr/bin/env python3

import json
import numpy as np
import onnxruntime as ort
import torch
import torchaudio
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import text

encoder_path = "../fastpitch_encoder.onnx"
decoder_path = "../fastpitch_decoder.onnx"
vocoder_path = "../hifigan_vocoder.onnx"
vocabulary_path = "../vocabulary.json"

with open(vocabulary_path, 'r', encoding='utf-8') as f:
    vocab = json.load(f)

token_to_id = {token: int(id_str) for id_str, token in vocab.items()}

def regulate_length(dur_pred, enc_out, pace):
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

def main():
    import re
    input_text = "اللُّغَةُ العَرَبِيَّةُ لُغَةٌ جَمِيلَةٌ وَغَنِيَّةٌ بِالمَعَانِي تَحْتَوِي عَلَى آلافِ الكَلِمَاتِ وَالتَّعْبِيرَاتِ الَّتِي تُعَبِّرُ عَنْ مَشَاعِرَ وَأَفْكَارٍ مُخْتَلِفَةٍ هِيَ لُغَةُ القُرْآنِ الكَرِيمِ وَالأَدَبِ العَرَبِيِّ العَرِيقِ تَتَمَيَّزُ بِجَمَالِ نُطْقِهَا وَوُضُوحِ مَعَانِيهَا كُلُّ حَرْفٍ فِيهَا لَهُ مَكَانَتُهُ وَقِيمَتُهُ"
    
    cleaned_text = re.sub(r'[\.\?\!\,\;\:]+', '', input_text).strip()
    
    print(f"Input text: {cleaned_text}")
    print(f"Text length: {len(cleaned_text)} characters")
    
    tokens = text.arabic_to_tokens(cleaned_text, append_space=False)
    print(f"Tokens: {tokens}")
    
    token_ids = text.tokens_to_ids(tokens, token_to_id)
    print(f"Token IDs: {token_ids}")
    
    encoder_session = ort.InferenceSession(encoder_path)
    decoder_session = ort.InferenceSession(decoder_path)
    vocoder_session = ort.InferenceSession(vocoder_path)
    
    inputs_np = np.array([token_ids], dtype=np.int64)
    print(f"Encoder input shape: {inputs_np.shape}")
    
    encoder_outputs = encoder_session.run(None, {'inputs': inputs_np})
    enc_out = encoder_outputs[0]
    dur_pred = encoder_outputs[1]
    pitch_pred = encoder_outputs[2]
    
    print(f"Encoder output shapes: enc_out={enc_out.shape}, dur_pred={dur_pred.shape}, pitch_pred={pitch_pred.shape}")
    
    pace = 0.9
    enc_rep, dec_lens = regulate_length(dur_pred, enc_out, pace)
    print(f"Length regulated: enc_rep shape={enc_rep.shape}, dec_lens={dec_lens}")
    
    if enc_rep.ndim == 2:
        enc_rep = enc_rep[np.newaxis, :]
    
    dec_lens_np = np.array([dec_lens], dtype=np.int64)
    
    decoder_outputs = decoder_session.run(None, {
        'enc_rep': enc_rep.astype(np.float32),
        'dec_lens': dec_lens_np
    })
    mel_out = decoder_outputs[0]
    print(f"Decoder output shape: {mel_out.shape}")
    
    if mel_out.ndim == 3:
        mel_input = mel_out
    else:
        mel_input = mel_out[np.newaxis, :]
    
    vocoder_outputs = vocoder_session.run(None, {'mel': mel_input.astype(np.float32)})
    audio = vocoder_outputs[0]
    print(f"Vocoder output shape: {audio.shape}")
    
    if audio.ndim == 3:
        audio = audio[0, 0]
    elif audio.ndim == 2:
        audio = audio[0] if audio.shape[0] == 1 else audio[:, 0]
    
    import torch
    if audio.ndim == 1:
        audio_tensor = torch.from_numpy(audio).unsqueeze(0)
    else:
        audio_tensor = torch.from_numpy(audio)
    
    output_path = "test_output.wav"
    torchaudio.save(output_path, audio_tensor, 22050)
    
    print(f"\n✓ Success! Audio saved to: {output_path}")
    print(f"  Duration: {len(audio_tensor[0]) / 22050:.2f} seconds")
    print(f"  Sample rate: 22050 Hz")

if __name__ == '__main__':
    main()

