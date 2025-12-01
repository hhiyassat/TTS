# Simple Python Test Script Guide

This guide shows you how to test the ONNX models with a simple Python script that will 100% work.

## Prerequisites

Install required packages:

```bash
pip install onnxruntime numpy torch torchaudio
```

## Files Needed

Make sure you have this structure:

```
onnx_models/
├── fastpitch_encoder.onnx
├── fastpitch_decoder.onnx
├── hifigan_vocoder.onnx
├── vocabulary.json
└── test_python/
    ├── test_simple.py
    └── TEST_GUIDE.md
```

## Run the Test

```bash
cd onnx_run/onnx_models/test_python
python3 test_simple.py
```

The script uses relative paths to find the ONNX models and vocabulary.json in the parent directory.

This will:
1. Load the vocabulary mapping from `../vocabulary.json`
2. Convert Arabic paragraph text to token IDs (full vocalized Arabic text)
3. Run encoder inference using `../fastpitch_encoder.onnx`
4. Run decoder inference using `../fastpitch_decoder.onnx`
5. Run vocoder inference using `../hifigan_vocoder.onnx`
6. Save output to `test_output.wav` in the test_python folder

The test uses a complete Arabic paragraph about the Arabic language, fully vocalized with diacritics for best quality output.

## Expected Output

```
Input text: اللُّغَةُ العَرَبِيَّةُ لُغَةٌ جَمِيلَةٌ...
Text length: 348 characters
Tokens: ['aa', 'l', '_dbl_', 'u', 'g', 'a', 't', ...]
Token IDs: [37, 27, 3, 35, 24, 34, 7, ...]
Encoder input shape: (1, X)
Encoder output shapes: enc_out=(1, X, 384), dur_pred=(1, X), pitch_pred=(1, 1, X)
Length regulated: enc_rep shape=(Y, 384), dec_lens=Y
Decoder output shape: (1, 80, Y)
Vocoder output shape: (1, 1, Z)

✓ Success! Audio saved to: test_output.wav
  Duration: ~25-30 seconds
  Sample rate: 22050 Hz
```

**Note**: The test uses a complete Arabic paragraph (348 characters) about the Arabic language, fully vocalized with diacritics. This produces longer audio (~25-30 seconds) compared to a single word test. The paragraph text is automatically cleaned to remove punctuation before processing.

## How It Works

### Step 1: Load Vocabulary

```python
import json

with open('vocabulary.json', 'r', encoding='utf-8') as f:
    vocab = json.load(f)

token_to_id = {token: int(id_str) for id_str, token in vocab.items()}
```

### Step 2: Convert Arabic to Buckwalter

```python
def arabic_to_buckwalter(text):
    mapping = {
        '\u0628': 'b', '\u062a': 't', '\u0625': '<', '\u0627': 'A',
        '\u064e': 'a', '\u064f': 'u', '\u0650': 'i', '\u0651': '~',
        # ... complete mapping
    }
    result = ''
    for char in text:
        result += mapping.get(char, char)
    return result
```

### Step 3: Buckwalter to Phonemes

```python
def simple_buckwalter_to_phonemes(buckw):
    phonemes = []
    i = 0
    while i < len(buckw):
        char = buckw[i]
        if char == '>':
            phonemes.append('<')
        elif char == 'A':
            phonemes.append('aa')
        elif char == 'a':
            phonemes.append('a')
        # ... handle all characters
        i += 1
    return phonemes
```

### Step 4: Phonemes to Tokens

```python
def phonemes_to_tokens(phonemes):
    tokens = []
    vowel_map = {'aa': 'aa', 'a': 'a', 'u': 'u', 'i': 'i'}
    for phon in phonemes:
        if phon in vowel_map:
            tokens.append(vowel_map[phon])
        else:
            tokens.append(phon)
    tokens.append('_eos_')  # Always append end token
    return tokens
```

### Step 5: Tokens to IDs

```python
def tokens_to_ids(tokens):
    return [token_to_id.get(token, 0) for token in tokens]
```

### Step 6: Run Encoder

```python
import onnxruntime as ort
import numpy as np

encoder_session = ort.InferenceSession('fastpitch_encoder.onnx')
inputs_np = np.array([token_ids], dtype=np.int64)
encoder_outputs = encoder_session.run(None, {'inputs': inputs_np})
enc_out, dur_pred, pitch_pred = encoder_outputs
```

### Step 7: Length Regulation

```python
def regulate_length(dur_pred, enc_out, pace):
    reps = (dur_pred / pace + 0.5).astype(np.int64)
    dec_lens = reps.sum(axis=1)
    max_len = int(dec_lens.max())
    
    reps_cumsum = np.cumsum(np.pad(reps, ((0, 0), (1, 0)), mode='constant'), axis=1)[:, None, :]
    range_ = np.arange(max_len)[None, :, None]
    mult = ((reps_cumsum[:, :, :-1] <= range_) & (reps_cumsum[:, :, 1:] > range_)).astype(np.float32)
    enc_rep = np.matmul(mult, enc_out)
    
    return enc_rep[0], dec_lens[0]
```

### Step 8: Run Decoder

```python
decoder_session = ort.InferenceSession('fastpitch_decoder.onnx')
enc_rep, dec_lens = regulate_length(dur_pred, enc_out, pace=0.9)
decoder_outputs = decoder_session.run(None, {
    'enc_rep': enc_rep.astype(np.float32),
    'dec_lens': np.array([dec_lens], dtype=np.int64)
})
mel_out = decoder_outputs[0]
```

### Step 9: Run Vocoder

```python
vocoder_session = ort.InferenceSession('hifigan_vocoder.onnx')
vocoder_outputs = vocoder_session.run(None, {'mel': mel_out.astype(np.float32)})
audio = vocoder_outputs[0]
```

### Step 10: Save Audio

```python
import torch
import torchaudio

if audio.ndim == 3:
    audio = audio[0, 0]
elif audio.ndim == 2:
    audio = audio[0] if audio.shape[0] == 1 else audio[:, 0]

audio_tensor = torch.from_numpy(audio).unsqueeze(0)
torchaudio.save('test_output.wav', audio_tensor, 22050)
```

## Troubleshooting

### Error: File not found
- Make sure you're in the `onnx_models/` directory
- Check that all `.onnx` files and `vocabulary.json` exist

### Error: Import error
- Install missing packages: `pip install onnxruntime numpy torch torchaudio`

### Error: Shape mismatch
- Check that token_ids is shape `[1, seq_len]` (batch dimension first)
- Check that all arrays have correct batch dimension

### Error: Vocabulary key not found
- Make sure `vocabulary.json` is loaded correctly
- Check that token exists in vocabulary (40 tokens total)

## Testing with Different Text

Edit the `text` variable in `test_simple.py`:

```python
text = "أَنَا اِسْمِي مُحَمَّد"  # Change this
```

## Complete Code

See `test_simple.py` for the complete working script.

