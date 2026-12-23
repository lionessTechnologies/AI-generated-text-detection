"""Checks of methods/select_llm.py on the CPU (no language model, seconds):
  1. S = (TPR@FPR=1% + TPR@FPR=5% + balanced accuracy) / 3 gives the validation score of every method and candidate
     language model of the paper (the values below, from the paper's validation runs).
  2. The choice: our method Ettin-150M, Fast-DetectGPT Falcon-7B, Binoculars Ettin-150M, GPTTrace Ettin-1B (the Ettin
     rows of the fine-tuned classifiers) and the LoRA classifier Falcon-7B (the highest of that column), both with the
     fine-tuned classifiers as one column and with GPTTrace as a method of its own.
  3. The command line on these rows. A row whose S is not the mean of its three measures is reported (exit 1).
  4. The measures on a small example worked by hand (TPR at the (floor(f n_H) + 1)-th highest Human score, the texts
     called before the score ranked first, the balanced accuracy).
  5. When the repository holds csv/results/validation_S.csv: its picks are those of the paper.

    python train_and_test/tests/test_select_llm.py
"""
import io
import contextlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "methods"))
import select_llm as SL  # noqa: E402

# (method, language model, TPR@FPR=1%, TPR@FPR=5%, balanced accuracy, S), in %: the validation of the paper
ROWS = [
    ("Our method", "Pythia-14M", 35.497488017555, 66.70472450688423, 82.78244334634009, 61.66155195692644),
    ("Our method", "Ettin-17M", 56.57343935654876, 70.90776146438336, 84.58305290359033, 70.68808457484081),
    ("Our method", "Ettin-32M", 60.5935970619272, 74.12692873345465, 85.7745261775972, 73.49835065765967),
    ("Our method", "Ettin-150M", 67.59254181519057, 78.9970170584374, 87.5261111249595, 78.03855666619582),
    ("Our method", "Ettin-1B", 22.840267968511224, 70.04171519672225, 84.82909159996366, 59.23702492173238),
    ("Our method", "Qwen2.5-0.5B-Base", 55.444426987290264, 76.26613523414179, 86.51611249390149, 72.74222490511117),
    ("Our method", "Qwen3-0.6B-Base", 35.91766838469314, 78.48952894888522, 87.60531613636174, 67.33750448998002),
    ("Our method", "Falcon-7B-Base", 37.917171567293984, 77.08451830419337, 86.2261872377608, 67.07595903641605),
    ("Fast-DetectGPT", "Pythia-14M", 23.194925879489638, 34.25031344494432, 63.56071601354621, 40.33531844599339),
    ("Fast-DetectGPT", "Ettin-17M", 27.338954855733377, 39.020412845916205, 63.201725254811294, 43.187030985486956),
    ("Fast-DetectGPT", "Ettin-32M", 30.69302062590653, 41.2854110840688, 65.25649225521308, 45.7449746550628),
    ("Fast-DetectGPT", "Ettin-150M", 35.123042505592835, 44.29530201342282, 67.26615991406526, 48.894834811026975),
    ("Fast-DetectGPT", "Ettin-1B", 27.86423121993592, 40.19798247986168, 53.876812485143574, 40.646342061647054),
    ("Fast-DetectGPT", "Qwen2.5-0.5B-Base", 24.82893690947382, 35.82532307364522, 61.31788475888252, 40.65738158066719),
    ("Fast-DetectGPT", "Qwen3-0.6B-Base", 26.655740391706956, 36.861427517823486, 63.8021209238239, 42.439762944451445),
    ("Fast-DetectGPT", "Falcon-7B-Base", 38.54922109955667, 45.720349747195385, 67.74873724949983, 50.67276936541729),
    ("Binoculars", "Pythia-14M", 10.776769837172521, 33.14567609869623, 63.09799676924717, 35.67348090170531),
    ("Binoculars", "Ettin-17M", 17.46523424375773, 37.76171628520622, 63.401622535026405, 39.542857687996786),
    ("Binoculars", "Ettin-32M", 21.91492325720514, 41.24689628045333, 64.89848548211197, 42.686768339923475),
    ("Binoculars", "Ettin-150M", 30.679909203399134, 45.110668600601485, 66.218830205079, 47.33646933635987),
    ("Binoculars", "Ettin-1B", 24.109447599380484, 40.55281035146807, 55.247497971328094, 39.96991864072555),
    ("Binoculars", "Qwen2.5-0.5B-Base", 15.87219640910916, 35.399201842154866, 62.06616483399342, 37.77918769508582),
    ("Binoculars", "Qwen3-0.6B-Base", 15.801722513131908, 35.641763158541686, 64.23800618453538, 38.56049728540299),
    ("Binoculars", "Falcon-7B-Base", 23.190828559956074, 46.05059370160041, 65.99534246799998, 45.078921576518816),
    ("fine-tuned classifier", "Pythia-14M", 80.83799645148082, 93.54442473044902, 94.27460079159275, 89.55234065784084),
    ("fine-tuned classifier", "Ettin-17M", 91.251535416951, 97.98007370001365, 96.77903644056231, 95.336881852509),
    ("fine-tuned classifier", "Ettin-32M", 92.3297393203221, 98.37587006960557, 97.08611983076293, 95.93057640689688),
    ("fine-tuned classifier", "Ettin-150M", 95.8646103452982, 99.11287020608708, 97.82994404258223, 97.60247486465583),
    ("fine-tuned classifier", "Ettin-1B", 96.58796233110414, 99.41312952094992, 98.07561075474273, 98.02556753559894),
    ("fine-tuned classifier", "Qwen2.5-0.5B-Base", 88.57649788453664, 96.8609253446158, 95.93967517401393, 93.79236613438879),
    ("fine-tuned classifier", "Qwen3-0.6B-Base", 90.41899822574041, 97.74805513852873, 96.39688822164597, 94.85464719530502),
    ("fine-tuned classifier", "Falcon-7B-Base", 98.45775897365907, 99.68609253446158, 98.74437013784632, 98.96274054865565),
    ("DeBERTa-v3-large", "DeBERTa-v3-large", 92.78012829261635, 99.14016650743824, 96.6220827077931, 96.18079250261589),
]
COLUMNS = ["method", "language_model", "tpr1", "tpr5", "balanced_acc", "S"]
# the picks of the paper, by a word of the method's name
PAPER = {"our": "Ettin-150M", "fast-detectgpt": "Falcon-7B", "binoculars": "Ettin-150M", "gpttrace": "Ettin-1B",
         "fine-tuned": "Falcon-7B", "lora": "Falcon-7B"}
OK = []


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}" + (f": {detail}" if detail else ""), flush=True)


def paper_picks(picks: dict) -> tuple:
    """(the methods whose pick is the paper's, the methods whose pick is not): by a word of the method's name."""
    good, bad = [], []
    for method, row in picks.items():
        word = next((w for w in PAPER if w in str(method).lower()), None)
        if word is not None:
            (good if str(row["language_model"]).startswith(PAPER[word]) else bad).append(f"{method}: {row['language_model']}")
    return good, bad


def main() -> int:
    table = pd.DataFrame(ROWS, columns=COLUMNS)
    again = [SL.score_S(a, b, c) for a, b, c in zip(table["tpr1"], table["tpr5"], table["balanced_acc"])]
    check("1. S = (TPR@1% + TPR@5% + balanced accuracy) / 3 for every method and candidate (33 rows)",
          again == table["S"].tolist(), f"largest difference {np.max(np.abs(np.array(again) - table['S'].to_numpy())):.1e}")

    picks = SL.choose(table)
    good, bad = paper_picks(picks)
    want = {"Our method": "Ettin-150M", "Fast-DetectGPT": "Falcon-7B-Base", "Binoculars": "Ettin-150M",
            "fine-tuned classifier": "Falcon-7B-Base", "GPTTrace": "Ettin-1B", "DeBERTa-v3-large": "DeBERTa-v3-large"}
    check("2. the picks of the paper, the fine-tuned classifiers as one column (GPTTrace: its Ettin rows)",
          {m: r["language_model"] for m, r in picks.items()} == want and not bad, ", ".join(good))
    split = table.copy()
    ettin_ft = (split["method"] == "fine-tuned classifier") & split["language_model"].str.startswith("Ettin")
    split.loc[ettin_ft, "method"] = "GPTTrace"
    split.loc[split["method"] == "fine-tuned classifier", "method"] = "LoRA classifier"
    picks2 = SL.choose(split)
    good2, bad2 = paper_picks(picks2)
    check("2. the same picks with GPTTrace as a method of its own and the other fine-tuned classifiers as the LoRA "
          "classifier", picks2["GPTTrace"]["language_model"] == "Ettin-1B"
          and picks2["LoRA classifier"]["language_model"] == "Falcon-7B-Base" and not bad2 and len(good2) == 5,
          ", ".join(good2))
    tie = pd.DataFrame([("m", "first", 1.0, 1.0, 1.0, 1.0), ("m", "second", 1.0, 1.0, 1.0, 1.0)], columns=COLUMNS)
    check("2. of equal S the first row", SL.choose(tie)["m"]["language_model"] == "first")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "validation_S.csv"
        table.to_csv(path, index=False, float_format="%.17g")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = SL.main(["--validation", str(path)])
        text = out.getvalue()
        lines = {line.split()[0] + " " + line.split()[1] if line.startswith("Our") else line.split()[0]: line
                 for line in text.splitlines()[1:] if line.strip()}
        check("3. the command line prints the picks and exits 0", code == 0 and "Ettin-150M" in lines.get("Our method", "")
              and "Ettin-1B" in lines.get("GPTTrace", "") and "Falcon-7B-Base" in lines.get("Fast-DetectGPT", ""),
              f"exit {code}, {len(lines)} methods")
        broken = table.copy()
        broken.loc[3, "S"] += 0.01
        broken.to_csv(path, index=False, float_format="%.17g")
        with contextlib.redirect_stdout(io.StringIO()):
            code2 = SL.main(["--validation", str(path)])
        check("3. a row whose S is not the mean of its three measures: exit 1", code2 == 1, f"exit {code2}")

    y = np.array([0] * 100 + [1] * 100)
    s = np.concatenate([np.arange(100, dtype=float), np.arange(100, dtype=float) + 50.5])
    # Human scores 0..99: at FPR 1% the threshold is the 2nd highest Human score (98), at 5% the 6th (94)
    t1, t5 = SL.tpr_at(s, y, 0.01), SL.tpr_at(s, y, 0.05)
    called = np.zeros(200, dtype=bool)
    called[100:110] = True                       # the ten lowest AI texts called before the score: ranked first
    m = SL.measures(s, y, s > 120.0, called)
    want = {"tpr1": 62.0, "tpr5": 66.0, "fpr": 0.0, "fnr": 60.0, "balanced_accuracy": 70.0, "accuracy": 70.0}
    check("4. TPR at the (floor(f n_H) + 1)-th highest Human score, the called texts first, the balanced accuracy",
          abs(t1 - 52.0) < 1e-9 and abs(t5 - 56.0) < 1e-9 and SL.tpr_at(np.where(called, s + 1000, s), y, 0.01) == m["tpr1"]
          and all(abs(m[k] - v) < 1e-9 for k, v in want.items()), f"TPR@1% {t1:.4f}, TPR@5% {t5:.4f}. With calls {m}")
    check("4. fewer than 20 texts of a label: NaN", np.isnan(SL.tpr_at(s[:110], y[:110], 0.01)))

    repo_csv = HERE.parents[1] / "csv" / "results" / "validation_S.csv"
    if repo_csv.is_file():
        t = pd.read_csv(repo_csv)
        good3, bad3 = paper_picks(SL.choose(t))
        check(f"5. {repo_csv.name} of the repository: the picks of the paper", not bad3 and len(good3) >= 5,
              ", ".join(good3 + bad3))
    else:
        print(f"(5. skipped: no {repo_csv})")
    print(f"checks passed: {sum(OK)} of {len(OK)}")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
