
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from onnx_run.onnx_converter import ONNXConverter
from src.config_loader import ConfigLoader


def main():
    config = ConfigLoader('../config/inference.yaml')
    
    converter = ONNXConverter(
        model_path=config.get_model_path(),
        vocoder_sd=config.get('vocoder_state_path'),
        vocoder_config=config.get('vocoder_config_path')
    )
    
    converter.export_all(output_dir='onnx_models', opset_version=14)


if __name__ == '__main__':
    main()
