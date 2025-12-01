# ONNX Models for Arabic TTS

This directory contains ONNX conversion tools and inference scripts for the Arabic TTS model.

## Structure

```
onnx_run/
├── convert_to_onnx.py      # Convert PyTorch models to ONNX
├── inference_onnx.py       # Run inference using ONNX models
├── onnx_converter.py       # ONNX conversion utilities
├── onnx_inference.py       # ONNX inference engine
├── onnx_models/            # Exported ONNX models
│   ├── fastpitch_encoder.onnx
│   ├── fastpitch_decoder.onnx
│   └── hifigan_vocoder.onnx
└── README.md               # This file
```

## Quick Start

### 1. Convert Models to ONNX

```bash
cd onnx_run
python convert_to_onnx.py
```

This will create three ONNX models in `onnx_models/` directory.

### 2. Run Inference

```bash
cd onnx_run
python inference_onnx.py
```

Edit `inference_onnx.py` to change the text:

```python
TEXT_TO_SYNTHESIZE = "أَنَا اِسْمِي مُحَمَّد عَوَّاد"
```

### 3. Deploy to Other Languages (Kotlin, C++, JavaScript, etc.)

**What you need from `onnx_models/` folder:**
- ✅ 3 ONNX model files (~228 MB total)
- ✅ `vocabulary.json` - Token-to-ID mapping

**What you need to implement:**
- ✅ Text preprocessing (Arabic → token IDs) - see section "Deployment Guide" below
- ✅ ONNX Runtime integration for your language

**What you DON'T need:**
- ❌ Python code or dependencies
- ❌ PyTorch or training files
- ❌ Any other files from this repository

See section "Deployment Guide" below for complete instructions.

## Model Details

### FastPitch Encoder (`fastpitch_encoder.onnx`)

**Purpose**: Converts Arabic text tokens to encoded features with duration and pitch predictions.

**Parameters**: 23,385,411 (23.39M parameters)

**Inputs**:
- `inputs`: Text token IDs (int64) - **REQUIRED**
  - Shape: `[batch, seq_len]`
  - Range: 0-39 (vocabulary size: 40 tokens)
  - Example: `[[5, 34, 29, 37, 1]]` (for "أَنَا")
- `speaker_id`: Speaker ID (int64) - **OPTIONAL**
  - Shape: `[batch]`
  - Range: 0-3
  - Example: `[0]`
  - **Important**: Check if this input exists using `session.get_inputs()` - some exported models may not have it

**Outputs**:
- `enc_out`: Encoded features
  - Shape: `[batch, seq_len, 384]`
  - Type: float32
- `dur_pred`: Duration predictions per token
  - Shape: `[batch, seq_len]`
  - Type: float32
  - Range: 0-75 frames
- `pitch_pred`: Pitch predictions per token
  - Shape: `[batch, 1, seq_len]`
  - Type: float32
  - Note: Shape is `[batch, 1, seq_len]` not `[batch, seq_len, 1]`

**Usage Example**:
```python
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession('onnx_models/fastpitch_encoder.onnx')

inputs = np.array([[5, 34, 29, 37, 1]], dtype=np.int64)

input_names = [inp.name for inp in session.get_inputs()]
input_feed = {'inputs': inputs}

if 'speaker_id' in input_names:
    speaker_id = np.array([0], dtype=np.int64)
    input_feed['speaker_id'] = speaker_id

outputs = session.run(None, input_feed)
enc_out, dur_pred, pitch_pred = outputs
```

### FastPitch Decoder (`fastpitch_decoder.onnx`)

**Purpose**: Converts encoded features to mel spectrogram.

**Parameters**: 21,876,368 (21.88M parameters)

**Inputs**:
- `enc_rep`: Length-regulated encoded features
  - Shape: `[batch, mel_len, 384]`
  - Type: float32
  - Created by repeating encoder output based on duration predictions
- `dec_lens`: Decoder lengths
  - Shape: `[batch]`
  - Type: int64
  - Total mel spectrogram length

**Outputs**:
- `mel_out`: Mel spectrogram
  - Shape: `[batch, 80, mel_len]`
  - Type: float32
  - 80 mel frequency bins

**Usage Example**:
```python
session = ort.InferenceSession('onnx_models/fastpitch_decoder.onnx')

enc_rep = np.random.randn(1, 200, 384).astype(np.float32)
dec_lens = np.array([200], dtype=np.int64)

outputs = session.run(None, {
    'enc_rep': enc_rep,
    'dec_lens': dec_lens
})

mel_out = outputs[0]
```

### HiFi-GAN Vocoder (`hifigan_vocoder.onnx`)

**Purpose**: Converts mel spectrogram to audio waveform.

**Parameters**: 13,926,017 (13.93M parameters)

**What is a Vocoder?**

A vocoder is a neural network that converts mel spectrograms (frequency representations) into actual audio waveforms (sound you can hear). 

In the TTS pipeline:
1. **Encoder** converts text → encoded features
2. **Decoder** converts encoded features → mel spectrogram (visual representation of sound frequencies)
3. **Vocoder** converts mel spectrogram → audio waveform (actual sound)

Think of it like this:
- **Mel spectrogram** = A "picture" of sound showing which frequencies are present over time
- **Vocoder** = The "printer" that turns that picture into actual sound waves

HiFi-GAN is a high-quality vocoder that produces natural-sounding speech from mel spectrograms. It uses Generative Adversarial Networks (GANs) to generate high-fidelity audio at 22050 Hz sample rate.

**Inputs**:
- `mel`: Mel spectrogram
  - Shape: `[batch, 80, time]`
  - Type: float32
  - 80 mel frequency bins

**Outputs**:
- `audio`: Audio waveform
  - Shape: `[batch, 1, samples]`
  - Type: float32
  - Sample rate: 22050 Hz

**Usage Example**:
```python
session = ort.InferenceSession('onnx_models/hifigan_vocoder.onnx')

mel = np.random.randn(1, 80, 200).astype(np.float32)

outputs = session.run(None, {'mel': mel})

audio = outputs[0]
```

## Complete Pipeline

The full TTS pipeline works as follows:

1. **Text Processing**: Convert Arabic text to token IDs
2. **Encoder**: Token IDs → Encoded features + Duration + Pitch
3. **Length Regulation**: Repeat encoder output based on durations
4. **Decoder**: Length-regulated features → Mel spectrogram
5. **Vocoder**: Mel spectrogram → Audio waveform

### Understanding the Vocoder Step

The **vocoder** is the final step that converts the mel spectrogram (a mathematical representation of sound frequencies) into actual audio that you can hear. 

**Mel Spectrogram** (input to vocoder):
- A 2D array showing frequency content over time
- Shape: `[batch, 80, time]` - 80 frequency bins
- Contains information about which frequencies are present, but not the actual sound waves

**Audio Waveform** (output from vocoder):
- Actual sound waves as numbers
- Shape: `[batch, 1, samples]` - samples are the audio data points
- Sample rate: 22050 Hz (22,050 numbers per second)
- Can be saved as WAV file and played directly

The HiFi-GAN vocoder uses deep learning to "synthesize" the actual sound waves from the frequency information, producing natural-sounding speech.

## Configuration

### Conversion Settings

Edit `convert_to_onnx.py`:

```python
converter.export_all(
    output_dir='onnx_models',
    opset_version=14
)
```

- `output_dir`: Directory to save ONNX models
- `opset_version`: ONNX opset version (14 recommended)

### Inference Settings

Edit `inference_onnx.py`:

```python
TEXT_TO_SYNTHESIZE = "أَنَا اِسْمِي مُحَمَّد عَوَّاد"
SPEED = 0.9
SPEAKER_ID = 0
```

- `SPEED`: Speaking speed (0.8-1.2)
- `SPEAKER_ID`: Speaker ID (0-3)

## Model Sizes

### File Sizes
- Encoder: 90MB
- Decoder: 84MB
- Vocoder: 54MB
- Total: 228MB

### Parameter Counts
- Encoder: 23,385,411 parameters (23.39M)
- Decoder: 21,876,368 parameters (21.88M)
- Vocoder: 13,926,017 parameters (13.93M)
- **Total: 59,187,796 parameters (59.19M)**

## Requirements

- onnxruntime >= 1.15.0
- numpy
- torch
- torchaudio

## Notes

- Models are exported with dynamic batch and sequence length support
- Encoder and decoder are separated for flexible deployment
- All models use ONNX opset version 14
- Models support variable-length inputs and outputs

## Cross-Language Integration (Kotlin, C++, JavaScript, etc.)

When integrating these ONNX models into other programming languages, focus on these critical aspects:

### 1. Text Preprocessing (Most Critical)

**Arabic Text → Token IDs Conversion**

The encoder expects token IDs (int64), not raw Arabic text. You must implement:

1. **Arabic to Buckwalter transliteration**: Convert Arabic script to Buckwalter format
   - Example: `أَنَا` → `>ana`
   - Handle diacritics: fatha (َ), damma (ُ), kasra (ِ), shadda (ّ), etc.
   - See `text/phonetise_buckwalter.py` for reference implementation

2. **Buckwalter to Phonemes**: Convert Buckwalter to phoneme tokens
   - Example: `>ana` → `['<', 'a', 'n', 'a']`
   - Handle word boundaries with `_+_` separator token
   - Handle shadda (doubling) with `_dbl_` token

3. **Phonemes to Token IDs**: Map phonemes to vocabulary indices
   - Vocabulary size: 40 tokens (0-39)
   - Special tokens:
     - `0`: `_pad_` (padding)
     - `1`: `_eos_` (end of sequence)
     - `2`: `_sil_` (silence)
     - `3`: `_dbl_` (doubling/shadda)
     - `4`: `_+_` (word separator)
   - Regular tokens: `5-39` (consonants and vowels)
     - Consonants: `<`, `b`, `t`, `^`, `j`, `H`, `x`, `d`, `*`, `r`, `z`, `s`, `$`, `S`, `D`, `T`, `Z`, `E`, `g`, `f`, `q`, `k`, `l`, `m`, `n`, `h`, `w`, `y`, `v`
     - Vowels: `a`, `u`, `i`, `aa`, `uu`, `ii`
   - Phoneme mapping: See `text/symbols.py` for complete vocabulary

**Key Implementation Points**:
- Text cleaning: Remove punctuation (`.`, `?`, `!`, `,`, `;`, `:`)
- Preserve diacritics for best quality
- Handle shadda (doubling mark) correctly
- Append `_eos_` token at the end

**Reference Implementation**:
```python
# Python reference (translate to your language)
from text import arabic_to_tokens, tokens_to_ids

tokens = arabic_to_tokens("أَنَا", append_space=False)
# Result: ['<', 'a', 'n', 'aa', '_eos_']

token_ids = tokens_to_ids(tokens, None)
# Result: [5, 34, 29, 37, 1] (int64 array)
# Token mapping: '<'=5, 'a'=34, 'n'=29, 'aa'=37, '_eos_'=1
```

### 2. Input/Output Data Types

**Critical Type Mappings**:

| Language | int64 | float32 | Array Shape |
|----------|-------|---------|-------------|
| **Kotlin** | `Long` | `Float` | `Array<LongArray>`, `Array<FloatArray>` |
| **C++** | `int64_t` | `float` | `std::vector<int64_t>`, `std::vector<float>` |
| **JavaScript** | `BigInt` or `number`* | `number` | `Int32Array`, `Float32Array` |
| **Java** | `long` | `float` | `long[][]`, `float[][]` |
| **Swift** | `Int64` | `Float` | `[[Int64]]`, `[[Float]]` |

*Note: JavaScript may need Int32Array for int64 depending on ONNX Runtime binding

**Shape Requirements**:
- All inputs must be 2D or 3D arrays (batch dimension first)
- Batch size is typically 1 for inference
- Sequence lengths are variable (dynamic)

### 3. ONNX Runtime Bindings

**Available Runtimes**:

- **Kotlin/Java**: `onnxruntime-android` or `onnxruntime-java`
- **C++**: `onnxruntime` C++ API
- **JavaScript/TypeScript**: `onnxruntime-node` or `onnxruntime-web`
- **Swift/iOS**: `onnxruntime-mobile-objc` or `onnxruntime-mobile-c`
- **Python**: `onnxruntime` (reference implementation)

**Session Creation**:
```kotlin
// Kotlin example
val session = OrtEnvironment.getEnvironment()
    .createSession("fastpitch_encoder.onnx", OrtSession.SessionOptions())
```

### 4. Pipeline Steps

**Step-by-Step Implementation**:

1. **Text → Tokens** (Your implementation)
   ```kotlin
   val text = "أَنَا اِسْمِي مُحَمَّد"
   val tokens = arabicToTokens(text)  // Implement this
   val tokenIds = tokensToIds(tokens)  // Implement this
   val inputArray = arrayOf(tokenIds.toLongArray())
   ```

2. **Encoder Inference**
   ```kotlin
   val inputNames = encoderSession.inputNames
   val encoderInputs = mutableMapOf<String, OnnxTensor>()
   encoderInputs["inputs"] = OrtUtil.reshape(inputArray, longArrayOf(1, tokenIds.size))
   
   if ("speaker_id" in inputNames) {
       encoderInputs["speaker_id"] = OrtUtil.reshape(longArrayOf(0L), longArrayOf(1))
   }
   
   val encoderOutputs = encoderSession.run(encoderInputs)
   val encOut = encoderOutputs[0].value as Array<FloatArray>
   val durPred = encoderOutputs[1].value as FloatArray
   val pitchPred = encoderOutputs[2].value as Array<FloatArray>
   // Note: pitchPred shape is [1, seq_len] (second dimension is 1)
   ```

3. **Length Regulation** (Critical)
   ```kotlin
   // Repeat encoder output based on duration predictions
   val pace = 0.9f  // speed parameter
   val reps = durPred.map { (it / pace + 0.5f).toInt() }
   val melLen = reps.sum()
   val encRep = regulateLength(encOut, reps, melLen)
   ```

4. **Decoder Inference**
   ```kotlin
   val decoderInputs = mapOf(
       "enc_rep" to OrtUtil.reshape(encRep, longArrayOf(1, melLen, 384)),
       "dec_lens" to OrtUtil.reshape(longArrayOf(melLen.toLong()), longArrayOf(1))
   )
   val decoderOutputs = decoderSession.run(decoderInputs)
   val melOut = decoderOutputs[0].value as Array<FloatArray>
   ```

5. **Vocoder Inference**
   ```kotlin
   val vocoderInputs = mapOf(
       "mel" to OrtUtil.reshape(melOut, longArrayOf(1, 80, melLen))
   )
   val vocoderOutputs = vocoderSession.run(vocoderInputs)
   val audio = vocoderOutputs[0].value as FloatArray
   ```

6. **Audio Output**
   - Sample rate: 22050 Hz
   - Format: Mono (1 channel)
   - Data type: Float32 (-1.0 to 1.0 range)
   - Save as WAV file or stream to audio player

### 5. Critical Implementation Details

**Length Regulation Algorithm**:
```python
# Python reference - translate to your language
import numpy as np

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
```

**Shape Handling**:
- Always check input/output shapes match expected dimensions
- Handle batch dimension: models expect `[batch, ...]` format
- Pitch prediction shape: `[batch, 1, seq_len]` (not `[batch, seq_len, 1]`)
- Vocoder output is `[batch, 1, samples]` - extract `[0, 0, :]` for mono audio
- Encoder may not have `speaker_id` input - check input names dynamically

**Memory Management**:
- ONNX models are ~228MB total - load once and reuse
- Pre-allocate buffers for variable-length outputs
- Clear intermediate arrays to free memory

### 6. Testing Your Implementation

**Test Cases**:
1. Simple text: `"أَنَا"` → Should produce ~0.5s audio
2. Diacritics: `"مُحَمَّد"` → Verify shadda handling
3. Long text: `"أَنَا اِسْمِي مُحَمَّد عَوَّاد"` → ~2-3s audio
4. Speed variation: Test `pace` values 0.8, 1.0, 1.2

**Validation**:
- Compare token IDs with Python reference implementation
- Verify encoder outputs match Python version
- Check audio sample rate is 22050 Hz
- Ensure audio duration matches expected length

### 7. Common Pitfalls

1. **Wrong token vocabulary**: Must use exact 40-token vocabulary from `text/symbols.py` (indices 0-39)
2. **Missing EOS token**: Always append `_eos_` (ID: 1) at end of sequence
3. **Shape mismatches**: Ensure batch dimension is first: `[1, seq_len]` not `[seq_len]`
4. **Type mismatches**: Use int64 for token IDs, float32 for all other arrays
5. **Length regulation errors**: Incorrect repetition leads to wrong audio length
6. **Audio format**: Vocoder outputs `[batch, 1, samples]` - extract correctly
7. **Punctuation handling**: Remove punctuation before tokenization
8. **Speaker ID input**: Always check if `speaker_id` input exists before using it - use `session.get_inputs()` to verify
9. **Pitch prediction shape**: Remember `pitch_pred` is `[batch, 1, seq_len]` not `[batch, seq_len, 1]`
10. **Token ID range**: Valid token IDs are 0-39, not 0-147 (old documentation may be incorrect)

### 8. Performance Optimization

- **Model Loading**: Load models once at app startup
- **Batch Processing**: Process multiple texts in parallel if supported
- **Memory**: Pre-allocate buffers for common text lengths
- **Threading**: ONNX Runtime supports multi-threading - configure session options
- **Quantization**: Consider INT8 quantization for mobile deployment (requires re-export)

### 9. Complete Vocabulary Reference

**Token ID to Symbol Mapping (40 tokens, indices 0-39)**:

```
 0: _pad_     10: H         20: T         30: h
 1: _eos_     11: x         21: Z         31: w
 2: _sil_     12: d         22: E         32: y
 3: _dbl_     13: *         23: g         33: v
 4: _+_       14: r         24: f         34: a
 5: <         15: z         25: q         35: u
 6: b         16: s         26: k         36: i
 7: t         17: $         27: l         37: aa
 8: ^         18: S         28: m         38: uu
 9: j         19: D         29: n         39: ii
```

**Special Tokens**:
- `_pad_` (0): Padding token (not used in inference)
- `_eos_` (1): End of sequence (must append at end)
- `_sil_` (2): Silence token
- `_dbl_` (3): Doubling/shadda marker
- `_+_` (4): Word separator

**Consonants** (5-33): `<`, `b`, `t`, `^`, `j`, `H`, `x`, `d`, `*`, `r`, `z`, `s`, `$`, `S`, `D`, `T`, `Z`, `E`, `g`, `f`, `q`, `k`, `l`, `m`, `n`, `h`, `w`, `y`, `v`

**Vowels** (34-39): `a`, `u`, `i`, `aa`, `uu`, `ii`

### 10. Resources

- **ONNX Runtime Docs**: https://onnxruntime.ai/docs/
- **Text Processing Reference**: See `text/phonetise_buckwalter.py` and `text/__init__.py`
- **Symbol Vocabulary**: See `text/symbols.py` for complete token list
- **Python Reference**: See `onnx_run/onnx_inference.py` for complete pipeline

## Deployment Guide

### What's in `onnx_models/` Folder?

The `onnx_models/` folder contains everything needed for deployment:

```
onnx_models/
├── fastpitch_encoder.onnx      (90 MB)
├── fastpitch_decoder.onnx      (84 MB)
├── hifigan_vocoder.onnx        (54 MB)
└── vocabulary.json             (Token-to-ID mapping)
```

**Total: ~228 MB**

### Quick Deployment Steps

1. **Copy `onnx_models/` folder** to your project
2. **Install ONNX Runtime** for your language:
   - Kotlin/Java: `onnxruntime-android` or `onnxruntime-java`
   - C++: `onnxruntime` C++ API
   - JavaScript: `onnxruntime-node` or `onnxruntime-web`
   - Swift/iOS: `onnxruntime-mobile-objc` or `onnxruntime-mobile-c`
3. **Implement text preprocessing** (see below)
4. **Load models and run inference** (see examples in "Cross-Language Integration" section)

### Text Preprocessing Implementation

You must implement Arabic text → token IDs conversion. The pipeline is:

```
Arabic Text → Buckwalter → Phonemes → Tokens → Token IDs
```

#### Step 1: Arabic to Buckwalter Transliteration

Convert Arabic script to Buckwalter format. Key mappings:

```python
# Main consonants and vowels
'\u0628': 'b', '\u062a': 't', '\u062b': '^', '\u062c': 'j',
'\u062d': 'H', '\u062e': 'x', '\u062f': 'd', '\u0630': '*',
'\u0631': 'r', '\u0632': 'z', '\u0633': 's', '\u0634': '$',
'\u0635': 'S', '\u0636': 'D', '\u0637': 'T', '\u0638': 'Z',
'\u0639': 'E', '\u063a': 'g', '\u0641': 'f', '\u0642': 'q',
'\u0643': 'k', '\u0644': 'l', '\u0645': 'm', '\u0646': 'n',
'\u0647': 'h', '\u0648': 'w', '\u064a': 'y', '\u0627': 'A',
'\u0623': '>', '\u0625': '<', '\u0622': '|'

# Diacritics
'\u064e': 'a',  # fatha
'\u064f': 'u',  # damma
'\u0650': 'i',  # kasra
'\u0651': '~',  # shadda
'\u064b': 'F',  # tanween fatha
'\u064c': 'N',  # tanween damma
'\u064d': 'K'   # tanween kasra
```

**Example**: `أَنَا` → `>ana`

#### Step 2: Buckwalter to Phonemes

Convert Buckwalter text to phoneme sequence. This is complex - see `text/phonetise_buckwalter.py` for complete reference implementation.

**Key points**:
- Handle shadda (`~`) - doubles the previous letter
- Handle diacritics (fatha `a`, damma `u`, kasra `i`)
- Handle word boundaries
- Normalize vowels (see vowel_map below)

**Example**: `>ana` → `['<', 'a', 'n', 'aa']`

#### Step 3: Phonemes to Tokens

Convert phonemes to token strings:

- **Shadda handling**: If phoneme is doubled (e.g., `bb`), split to `['b', '_dbl_']`
- **Word separator**: Add `_+_` between words (optional, based on `append_space` parameter)
- **Vowel normalization**: Map complex vowels to simple ones using `vowel_map`:

```python
vowel_map = {
    'aa': 'aa', 'AA': 'aa',
    'uu0': 'uu', 'uu1': 'uu', 'UU0': 'uu', 'UU1': 'uu',
    'ii0': 'ii', 'ii1': 'ii', 'II0': 'ii', 'II1': 'ii',
    'a': 'a', 'A': 'a',
    'u0': 'u', 'u1': 'u', 'U0': 'u', 'U1': 'u',
    'i0': 'i', 'i1': 'i', 'I0': 'i', 'I1': 'i'
}
```

**Example**: `['<', 'a', 'n', 'aa']` → `['<', 'a', 'n', 'aa', '_eos_']`

#### Step 4: Tokens to Token IDs

Map token strings to vocabulary indices using `vocabulary.json`:

```python
# Load vocabulary.json
vocab = {
    "_pad_": 0,
    "_eos_": 1,
    "_sil_": 2,
    "_dbl_": 3,
    "_+_": 4,
    "<": 5,
    "b": 6,
    "t": 7,
    # ... see vocabulary.json for complete list (40 tokens total)
}

token_ids = [vocab[token] for token in tokens]
```

**Example**: `['<', 'a', 'n', 'aa', '_eos_']` → `[5, 34, 29, 37, 1]`

#### Text Cleaning

Before processing, remove punctuation:

```python
import re
text = re.sub(r'[\.\?\!\,\;\:]+', '', text)
text = text.strip()
```

### Complete Example

```python
# Input
arabic_text = "أَنَا"

# Step 1: Arabic → Buckwalter
buckwalter = ">ana"

# Step 2: Buckwalter → Phonemes
phonemes = ['<', 'a', 'n', 'aa']

# Step 3: Phonemes → Tokens
tokens = ['<', 'a', 'n', 'aa', '_eos_']

# Step 4: Tokens → Token IDs
token_ids = [5, 34, 29, 37, 1]

# Final input to encoder
encoder_input = np.array([[5, 34, 29, 37, 1]], dtype=np.int64)
```

### Implementation Checklist

- [ ] Copy `onnx_models/` folder to your project
- [ ] Load `vocabulary.json` in your language
- [ ] Implement Arabic → Buckwalter transliteration
- [ ] Implement Buckwalter → Phonemes conversion
- [ ] Implement Phonemes → Tokens mapping
- [ ] Implement Tokens → Token IDs mapping
- [ ] Implement text cleaning (remove punctuation)
- [ ] Implement length regulation algorithm (see "Cross-Language Integration" section)
- [ ] Set up ONNX Runtime for your language
- [ ] Implement encoder inference
- [ ] Implement decoder inference
- [ ] Implement vocoder inference
- [ ] Handle audio output (22050 Hz, mono, float32)

### Reference Files

For complete implementation details, refer to:
- `text/phonetise_buckwalter.py` - Full Buckwalter conversion logic
- `text/__init__.py` - Token processing functions
- `text/symbols.py` - Complete vocabulary list
- `onnx_inference.py` - Complete Python pipeline reference

### 11. Getting Help

If you encounter issues:
1. Verify token IDs match Python reference implementation
2. Check input/output shapes at each step
3. Validate data types (int64 vs int32, float32 vs float64)
4. Test with simple single-word inputs first
5. Compare intermediate outputs with Python version

