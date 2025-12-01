
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from onnx_run.onnx_inference import ONNXTTSEngine


TEXT_TO_SYNTHESIZE = "اللُّغَةُ العَرَبِيَّةُ لُغَةٌ جَمِيلَةٌ وَغَنِيَّةٌ بِالمَعَانِي. تَحْتَوِي عَلَى آلافِ الكَلِمَاتِ وَالتَّعْبِيرَاتِ الَّتِي تُعَبِّرُ عَنْ مَشَاعِرَ وَأَفْكَارٍ مُخْتَلِفَةٍ. هِيَ لُغَةُ القُرْآنِ الكَرِيمِ وَالأَدَبِ العَرَبِيِّ العَرِيقِ. تَتَمَيَّزُ بِجَمَالِ نُطْقِهَا وَوُضُوحِ مَعَانِيهَا. كُلُّ حَرْفٍ فِيهَا لَهُ مَكَانَتُهُ وَقِيمَتُهُ."
OUTPUT_FILE = "../output/onnx_output_arabic_paragraph.wav"

SPEED = 0.9
SPEAKER_ID = 0

ENCODER_PATH = "onnx_models/fastpitch_encoder.onnx"
DECODER_PATH = "onnx_models/fastpitch_decoder.onnx"
VOCODER_PATH = "onnx_models/hifigan_vocoder.onnx"


def main():
    engine = ONNXTTSEngine(ENCODER_PATH, DECODER_PATH, VOCODER_PATH)
    
    print(f"Generating speech using ONNX models...")
    print(f"Text: {TEXT_TO_SYNTHESIZE}")
    
    result = engine.synthesize(
        text_input=TEXT_TO_SYNTHESIZE,
        output_path=OUTPUT_FILE,
        speed=SPEED,
        speaker_id=SPEAKER_ID
    )
    
    print(f"\n✓ Saved audio to: {result['output_path']}")
    print(f"  Text: {result['text']}")
    print(f"  Duration: {result['duration']:.2f} seconds")
    print(f"  Sample rate: {result['sample_rate']} Hz")


if __name__ == '__main__':
    main()
