"""DeBERTa-v3-large (microsoft/deberta-v3-large) fine-tuned on MAGE as a classifier of AI and Human texts. The recipe
(float32, 3 epochs, peak learning rate 1e-5, texts of up to 512 tokens, early stopping on the 5% validation hold-out)
and the code are in finetuning.py. Its tokenizer needs the packages sentencepiece and protobuf.

    python methods/deberta.py train --train data/mage.csv --out detectors/deberta-v3-large
    python methods/deberta.py score --detector detectors/deberta-v3-large --texts data/test.csv --out scores/deberta-v3-large_test.csv
    python methods/deberta.py score --detector detectors/deberta-v3-large --texts data/mage.csv --role validation --out scores/deberta-v3-large_validation.csv

The score of a text is logit(AI) - logit(Human); evaluate.py fits the threshold on the validation hold-out.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetuning  # noqa: E402

PRESET = "deberta-v3-large"


def main(argv=None) -> int:
    return finetuning.method_main(PRESET, argv, prog="deberta.py")


if __name__ == "__main__":
    sys.exit(main())
