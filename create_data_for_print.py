import pandas as pd
import numpy as np
import os
import json
import ast
import pickle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def parse_score_list(score_str):
    if pd.isna(score_str):
        return {}

    cleaned_str = str(score_str).replace('""', '"')
    try:
        data = json.loads(cleaned_str)
        if isinstance(data, dict):
            return data
        if isinstance(data, list):
            return {item[0]: item[1] for item in data if len(item) >= 2}
    except json.JSONDecodeError:
        pass

    try:
        data = ast.literal_eval(score_str)
        if isinstance(data, dict):
            return data
    except:
        pass
    return {}


def extract_compression_ratio(row, alg_name):
    scores = parse_score_list(row['Score list'])
    comp_size = scores.get(alg_name)

    if comp_size is not None and row['Length (bytes)'] > 0:
        ratio = (float(comp_size) / float(row['Length (bytes)'])) * 100.0
        return min(ratio, 100.0)
    return np.nan


def get_logistic_model():
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        LogisticRegression(max_iter=2000, class_weight='balanced')
    )


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_folder = os.path.join(base_dir, 'result_editing')
    os.makedirs(target_folder, exist_ok=True)

    csv_path = os.path.join(target_folder, 'text0_max_fix.csv')
    min_texts_required = 50

    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please ensure the path is correct.")
        return

    print(f"Loading full balanced dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    df['Target'] = (df['Type'] == 'GPT').astype(int)

    algorithms = []
    for score_str in df['Score list']:
        parsed = parse_score_list(score_str)
        if parsed:
            algorithms = list(parsed.keys())
            break

    if not algorithms:
        print("Error: Could not extract compression algorithms from the dataset.")
        return

    print("Calculating compression ratios...")
    for alg in algorithms:
        df[alg] = df.apply(lambda r: extract_compression_ratio(r, alg), axis=1)

    # ==============================================================
    # 0. CALCULATE DATA FOR TABLE 1 (100% OF DATA)
    # ==============================================================
    print("\nCalculating lengths and compression ratios on 100% of data...")
    max_len_full = int(df['Length (bytes)'].max())
    bin_size = 1000
    full_bins = {}

    h_count_all_full = len(df[df['Type'] == 'Human'])
    g_count_all_full = len(df[df['Type'] == 'GPT'])

    if h_count_all_full >= min_texts_required and g_count_all_full >= min_texts_required:
        full_bins['0-MAX'] = df

    for start in range(0, max_len_full + bin_size, bin_size):
        end = start + bin_size - 1
        subset = df[(df['Length (bytes)'] >= start) & (df['Length (bytes)'] <= end)]

        h_count = len(subset[subset['Type'] == 'Human'])
        g_count = len(subset[subset['Type'] == 'GPT'])

        if h_count >= min_texts_required and g_count >= min_texts_required:
            full_bins[f"{start}-{end}"] = subset

    bin_names = list(full_bins.keys())

    t1_data = {'Average Length': {}}
    bin_counts = {}  # <--- Added dictionary here to store counts
    for alg in algorithms:
        t1_data[alg] = {}

    for b_name in bin_names:
        b_df_full = full_bins[b_name]

        # Dynamically calculating and saving the Items per Class
        h_count_class = len(b_df_full[b_df_full['Type'] == 'Human'])
        bin_counts[b_name] = h_count_class

        # Calculating average length for 100% of the data
        h_len = b_df_full[b_df_full['Type'] == 'Human']['Length (bytes)'].mean()
        g_len = b_df_full[b_df_full['Type'] == 'GPT']['Length (bytes)'].mean()
        t1_data['Average Length'][b_name] = (f"{h_len:.0f}", f"{g_len:.0f}")

        for alg in algorithms:
            b_df_alg_full = b_df_full.dropna(subset=[alg])
            h_count = len(b_df_alg_full[b_df_alg_full['Type'] == 'Human'])
            g_count = len(b_df_alg_full[b_df_alg_full['Type'] == 'GPT'])

            if h_count < min_texts_required or g_count < min_texts_required:
                t1_data[alg][b_name] = ("-", "-")
            else:
                # Calculating average compression ratio for 100% of the data
                h_comp = b_df_alg_full[b_df_alg_full['Type'] == 'Human'][alg].mean()
                g_comp = b_df_alg_full[b_df_alg_full['Type'] == 'GPT'][alg].mean()
                t1_data[alg][b_name] = (f"{h_comp:.1f}\\%", f"{g_comp:.1f}\\%")

    # ==============================================================
    # 1. TRAIN/TEST SPLIT
    # ==============================================================
    num_samples = len(df)
    train_size_requested = int(num_samples * 0.001)
    train_size = max(train_size_requested, 40)

    if train_size >= num_samples:
        print("Dataset too small to perform 0.1% split. Terminating.")
        return

    train_idx, test_idx = train_test_split(
        np.arange(num_samples),
        train_size=train_size,
        stratify=df['Target'],
        random_state=42
    )

    df_train = df.iloc[train_idx].copy()
    df_test = df.iloc[test_idx].copy()

    print(f"\nData split completed.")
    print(f"Train set: {len(df_train)} samples")
    print(f"Test set:  {len(df_test)} samples")

    # Creating the bins only for the Test set for Accuracy and F1 (Table 2)
    test_bins = {}
    for b_name in bin_names:
        if b_name == '0-MAX':
            test_bins[b_name] = df_test
        else:
            start, end = map(int, b_name.split('-'))
            test_bins[b_name] = df_test[(df_test['Length (bytes)'] >= start) & (df_test['Length (bytes)'] <= end)]

    # ==============================================================
    # 2. MODEL TRAINING & TABLE 2 DATA COLLECTION
    # ==============================================================
    print("\nTraining Models on 0.1% and Evaluating on 99.9% Test Set...")
    t2_data = {'Baseline': {'Length Only': {}}}
    for alg in algorithms:
        t2_data[alg] = {'Comp Only': {}, 'Comp + Length': {}}

    X_train_len = df_train[['Length (bytes)']].values
    y_train_len = df_train['Target'].values
    model_baseline = get_logistic_model().fit(X_train_len, y_train_len)

    models = {}
    for alg in algorithms:
        train_clean = df_train.dropna(subset=[alg])
        y_train_clean = train_clean['Target'].values

        model_comp = get_logistic_model().fit(train_clean[[alg]].values, y_train_clean)
        model_both = get_logistic_model().fit(train_clean[['Length (bytes)', alg]].values, y_train_clean)
        models[alg] = {'comp': model_comp, 'both': model_both}

    for b_name in bin_names:
        b_df = test_bins[b_name]

        if len(b_df) == 0:
            t2_data['Baseline']['Length Only'][b_name] = ("-", "-")
            for alg in algorithms:
                t2_data[alg]['Comp Only'][b_name] = ("-", "-")
                t2_data[alg]['Comp + Length'][b_name] = ("-", "-")
            continue

        X_test_len = b_df[['Length (bytes)']].values
        y_test_base = b_df['Target'].values
        preds_base = model_baseline.predict(X_test_len)
        acc_base = accuracy_score(y_test_base, preds_base)
        f1_base = f1_score(y_test_base, preds_base, zero_division=0)
        t2_data['Baseline']['Length Only'][b_name] = (f"{acc_base * 100:.1f}\\%", f"{f1_base:.3f}")

        for alg in algorithms:
            b_df_alg = b_df.dropna(subset=[alg])
            h_count = len(b_df_alg[b_df_alg['Type'] == 'Human'])
            g_count = len(b_df_alg[b_df_alg['Type'] == 'GPT'])

            if h_count < min_texts_required or g_count < min_texts_required:
                t2_data[alg]['Comp Only'][b_name] = ("-", "-")
                t2_data[alg]['Comp + Length'][b_name] = ("-", "-")
            else:
                y_test_alg = b_df_alg['Target'].values

                preds_comp = models[alg]['comp'].predict(b_df_alg[[alg]].values)
                acc_c = accuracy_score(y_test_alg, preds_comp)
                f1_c = f1_score(y_test_alg, preds_comp, zero_division=0)
                t2_data[alg]['Comp Only'][b_name] = (f"{acc_c * 100:.1f}\\%", f"{f1_c:.3f}")

                preds_both = models[alg]['both'].predict(b_df_alg[['Length (bytes)', alg]].values)
                acc_b = accuracy_score(y_test_alg, preds_both)
                f1_b = f1_score(y_test_alg, preds_both, zero_division=0)
                t2_data[alg]['Comp + Length'][b_name] = (f"{acc_b * 100:.1f}\\%", f"{f1_b:.3f}")

    # ==============================================================
    # 3. EVALUATE FULL DATA FOR GRAPHING RESULTS
    # ==============================================================
    print("\nEvaluating test set for graphing and compiling 100% compression stats...")
    alg_results = []
    for alg in algorithms:
        test_clean = df_test.dropna(subset=[alg])
        if not test_clean.empty:
            y_true = test_clean['Target'].values

            preds_comp = models[alg]['comp'].predict(test_clean[[alg]].values)
            acc_c = accuracy_score(y_true, preds_comp)
            f1_c = f1_score(y_true, preds_comp, zero_division=0)

            preds_both = models[alg]['both'].predict(test_clean[['Length (bytes)', alg]].values)
            acc_b = accuracy_score(y_true, preds_both)
            f1_b = f1_score(y_true, preds_both, zero_division=0)

            # Calculating compression ratios from 100% of the data (original df)
            df_full_clean = df.dropna(subset=[alg])
            avg_comp = df_full_clean[alg].mean()
            gpt_comp = df_full_clean[df_full_clean['Type'] == 'GPT'][alg].mean()
            human_comp = df_full_clean[df_full_clean['Type'] == 'Human'][alg].mean()

            if pd.isna(gpt_comp): gpt_comp = 0.0
            if pd.isna(human_comp): human_comp = 0.0

            alg_results.append({
                'alg': alg,
                'test_clean': test_clean,
                'acc_c': acc_c,
                'f1_c': f1_c,
                'acc_b': acc_b,
                'f1_b': f1_b,
                'avg_comp': avg_comp,
                'gpt_comp': gpt_comp,
                'human_comp': human_comp
            })

    # ==============================================================
    # 4. EXPORT RAW DATA TO PICKLE
    # ==============================================================
    raw_data_path = os.path.join(target_folder, 'experiment_raw_data.pkl')
    print(f"\nSaving processed models, results, and RAW DATA to {raw_data_path}...")

    export_dict = {
        't1_data': t1_data,
        't2_data': t2_data,
        'alg_results': alg_results,
        'models': models,
        'bin_names': bin_names,
        'bin_counts': bin_counts,  # <--- Added the export here
        'algorithms': algorithms,
        'num_train': len(df_train),
        'num_test': len(df_test),
        'df_full': df,
        'df_train': df_train,
        'df_test': df_test
    }

    with open(raw_data_path, 'wb') as f:
        pickle.dump(export_dict, f)

    print("Export complete! You can now run the visualization script.")


if __name__ == "__main__":
    main()