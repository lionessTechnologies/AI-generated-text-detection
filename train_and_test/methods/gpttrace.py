"""GPTTrace-1B: the Ettin encoder of 1B parameters (jhu-clsp/ettin-encoder-1b) fine-tuned on MAGE in the manner of the
GPTTrace detector. The released GPTTrace weights are not used: their training data include RAID, one of the test
datasets. The recipe (float32, 3 epochs, peak learning rate 5e-5, texts of up to 2,048 tokens, early stopping on the
5% validation hold-out) and the code are in finetuning.py. The option --size 150m gives GPTTrace-150M.

    python methods/gpttrace.py train --train data/mage.csv --out detectors/gpttrace-1b
    python methods/gpttrace.py score --detector detectors/gpttrace-1b --texts data/test.csv --out out/gpttrace-1b_test.csv
    python methods/gpttrace.py score --detector detectors/gpttrace-1b --texts data/mage.csv --role validation --out out/gpttrace-1b_validation.csv

The score of a text is logit(AI) - logit(Human), and evaluate.py fits the threshold on the validation hold-out.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetuning  # noqa: E402

SIZES = {"1b": "gpttrace-1b", "150m": "gpttrace-150m"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    size = "1b"
    if "--size" in argv:
        i = argv.index("--size")
        size = argv[i + 1] if i + 1 < len(argv) else ""
        del argv[i:i + 2]
    if size not in SIZES:
        raise SystemExit("--size: 1b (GPTTrace-1B, the paper) or 150m")
    return finetuning.method_main(SIZES[size], argv, prog="gpttrace.py")


if __name__ == "__main__":
    sys.exit(main())
