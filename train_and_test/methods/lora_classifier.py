"""The LoRA classifier: Falcon-7B (tiiuae/falcon-7b) fine-tuned on MAGE with low-rank adapters (LoRA: rank 16, alpha
32, dropout 0.05 on query_key_value, dense, dense_h_to_4h and dense_4h_to_h) and a classification head on the last
token of a text. Falcon-7B stays frozen in float16, while the adapters and the head are trained in float32 (3 epochs,
peak learning rate 5e-5, texts of up to 2,048 tokens, early stopping on the 5% validation hold-out). The recipe and
the code are in finetuning.py. A GPU of 24 GB suffices.

    python methods/lora_classifier.py train --train data/mage.csv --out detectors/lora-falcon-7b
    python methods/lora_classifier.py score --detector detectors/lora-falcon-7b --texts data/test.csv --out out/lora-falcon-7b_test.csv
    python methods/lora_classifier.py score --detector detectors/lora-falcon-7b --texts data/mage.csv --role validation --out out/lora-falcon-7b_validation.csv

The score of a text is logit(AI) - logit(Human), and evaluate.py fits the threshold on the validation hold-out.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetuning  # noqa: E402

PRESET = "lora-falcon-7b"


def main(argv=None) -> int:
    return finetuning.method_main(PRESET, argv, prog="lora_classifier.py")


if __name__ == "__main__":
    sys.exit(main())
