"""Download the Gemma 4 E2B quantized variants from Hugging Face."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = 'supmine/gemma4-e2b-quant-variants'
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'quantized_models'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT,
                        help='Folder for the downloads (default: quantized_models in the project)')
    args = parser.parse_args()
    output = args.out.expanduser().resolve()
    snapshot_download(repo_id=REPO_ID, repo_type='model',
                      allow_patterns=['variants/*.litertlm'], local_dir=output)

    models = sorted((output / 'variants').rglob('*.litertlm'))
    if not models:
        parser.exit(1, 'No .litertlm variants found in the download folder.\n')
    print(f'{len(models)} model files in {output / "variants"}')
    for model in models:
        print(model)


if __name__ == '__main__':
    main()
