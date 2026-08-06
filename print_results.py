import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt


def escape_latex(text):
    return str(text).replace('_', '\\_')


def clean_name(text):
    text = str(text)
    idx = text.upper().find("(LLM")
    if idx != -1:
        text = text[:idx]
    return text.strip()


def draw_plot(ax, df_plot, alg_name, model, mode, acc, f1, y_ticks_pos='left'):
    human_mask = df_plot['Type'] == 'Human'
    gpt_mask = df_plot['Type'] == 'GPT'

    human_x = df_plot.loc[human_mask, 'Length (bytes)'].values
    gpt_x = df_plot.loc[gpt_mask, 'Length (bytes)'].values

    human_y = df_plot.loc[human_mask, alg_name].values
    gpt_y = df_plot.loc[gpt_mask, alg_name].values

    max_x = max(df_plot['Length (bytes)'].max() + 500, 500)
    max_y = 105.0

    h_scatter = ax.scatter(human_x, human_y, color='blue', alpha=0.3, s=10, label='Human')
    g_scatter = ax.scatter(gpt_x, gpt_y, color='red', alpha=0.3, s=10, label='AI')

    xx, yy = np.meshgrid(np.linspace(0, max_x, 200), np.linspace(0, max_y, 200))

    display_alg = clean_name(alg_name)

    if mode == 'comp':
        grid_features = yy.ravel().reshape(-1, 1)
        title = f'[{display_alg}] Comp Only | Acc: {acc * 100:.1f}% | F1: {f1:.3f}'
    else:
        grid_features = np.c_[xx.ravel(), yy.ravel()]
        title = f'[{display_alg}] Comp + Length | Acc: {acc * 100:.1f}% | F1: {f1:.3f}'

    if hasattr(model, 'predict_proba'):
        Z = model.predict_proba(grid_features)[:, 1]
        Z = Z.reshape(xx.shape)
        ax.contour(xx, yy, Z, levels=[0.5], colors='black', linestyles='--', linewidths=2)

    if y_ticks_pos == 'right':
        ax.yaxis.tick_right()
        ax.set_ylabel('Compression Ratio (%)', fontsize=16, fontweight='bold', labelpad=40)
        ax.yaxis.set_label_position("right")
    elif y_ticks_pos == 'none':
        ax.set_yticks([])
    else:
        ax.yaxis.tick_left()

    ax.set_xlabel('Answer Length (bytes)', fontsize=14, fontweight='bold', labelpad=8)
    ax.set_title(title, fontsize=14, fontweight='bold', loc='center')
    ax.set_xlim(0, max_x)
    ax.set_ylim(0, max_y)
    ax.grid(True, linestyle=':', alpha=0.6)

    return h_scatter, g_scatter


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_folder = os.path.join(base_dir, 'result_editing')
    graphs_folder = os.path.join(base_dir, 'exp_graphs')
    os.makedirs(target_folder, exist_ok=True)
    os.makedirs(graphs_folder, exist_ok=True)

    raw_data_path = os.path.join(target_folder, 'experiment_raw_data.pkl')

    if not os.path.exists(raw_data_path):
        print(f"Error: {raw_data_path} not found. Please run the processing script first.")
        return

    print(f"Loading raw data from {raw_data_path}...")
    with open(raw_data_path, 'rb') as f:
        data = pickle.load(f)

    t1_data = data['t1_data']
    t2_data = data['t2_data']
    alg_results = data['alg_results']
    models = data['models']
    bin_names = data['bin_names']
    algorithms = data['algorithms']
    num_train = data['num_train']
    num_test = data['num_test']

    # ==============================================================
    # 1. GENERATE VISUAL GRAPHS (exp_graphs) - Individual images
    # ==============================================================
    print("\nGenerating visual graphs...")
    for res in alg_results:
        alg = res['alg']
        test_clean = res['test_clean']
        acc_c = res['acc_c']
        f1_c = res['f1_c']
        acc_b = res['acc_b']
        f1_b = res['f1_b']

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        h_scatter, g_scatter = draw_plot(axes[0], test_clean, alg, models[alg]['comp'], mode='comp', acc=acc_c, f1=f1_c,
                                         y_ticks_pos='right')
        draw_plot(axes[1], test_clean, alg, models[alg]['both'], mode='both', acc=acc_b, f1=f1_b, y_ticks_pos='left')

        fig.legend([h_scatter, g_scatter], ['Human', 'AI'], loc='lower center', ncol=2, fontsize=14, markerscale=3,
                   bbox_to_anchor=(0.5, 0))

        fig.tight_layout(pad=2.0, w_pad=5.0, rect=[0, 0.08, 1, 1])

        display_alg = clean_name(alg)
        safe_alg_name = escape_latex(display_alg).replace('\\', '')
        save_name = os.path.join(graphs_folder, f'compression_analysis_{safe_alg_name}.png')
        fig.savefig(save_name, dpi=250, bbox_inches='tight')
        plt.close(fig)
        print(f"- Saved individual graph for {display_alg} at: {save_name}")

    # ==============================================================
    # 1.B GENERATE COMBINED SPLIT GRAPHS (CHUNKS OF 4) - Multiple images
    # ==============================================================
    if alg_results:
        chunk_size = 3
        print(f"\nGenerating COMBINED images for algorithms (split into chunks of {chunk_size})...")
        alg_results.sort(key=lambda x: x['acc_b'], reverse=True)

        chunks = [alg_results[i:i + chunk_size] for i in range(0, len(alg_results), chunk_size)]

        for chunk_idx, chunk in enumerate(chunks):
            num_algs_in_chunk = len(chunk)
            fig_combined, axes_combined = plt.subplots(num_algs_in_chunk, 2, figsize=(16, 6 * num_algs_in_chunk))

            title_text = f"Dataset Split: {num_train:,} Training Samples | {num_test:,} Test Samples"
            fig_combined.suptitle(title_text, fontsize=20, fontweight='bold')

            if num_algs_in_chunk == 1:
                axes_combined = np.array([axes_combined])

            h_scatter, g_scatter = None, None
            for i, res in enumerate(chunk):
                alg = res['alg']

                h_scatter, g_scatter = draw_plot(axes_combined[i, 0], res['test_clean'], alg, models[alg]['comp'],
                                                 mode='comp', acc=res['acc_c'], f1=res['f1_c'], y_ticks_pos='right')
                draw_plot(axes_combined[i, 1], res['test_clean'], alg, models[alg]['both'], mode='both',
                          acc=res['acc_b'], f1=res['f1_b'], y_ticks_pos='left')

            fig_combined.legend([h_scatter, g_scatter], ['Human', 'AI'], loc='lower center', ncol=2, fontsize=18,
                                markerscale=3, bbox_to_anchor=(0.5, 0.01))

            fig_combined.tight_layout(pad=2.0, w_pad=5.0, h_pad=4.0, rect=[0, 0.05, 1, 0.96])

            combined_save_path = os.path.join(graphs_folder, f'00_ALL_ALGORITHMS_COMBINED_Part{chunk_idx + 1}.png')
            fig_combined.savefig(combined_save_path, dpi=200, bbox_inches='tight')
            plt.close(fig_combined)
            print(f"- Saved COMBINED graph Part {chunk_idx + 1} at: {combined_save_path}")

    # ==============================================================
    # 2. GENERATE TRANSPOSED LATEX TABLES
    # ==============================================================
    alg_avg_comp = {res['alg']: res['avg_comp'] for res in alg_results}
    alg_acc_both = {res['alg']: res['acc_b'] for res in alg_results}

    algs_t1_sorted = sorted(algorithms, key=lambda x: alg_avg_comp.get(x, 0), reverse=True)
    algs_t2_sorted = sorted(algorithms, key=lambda x: alg_acc_both.get(x, 0), reverse=False)

    header_bins = [escape_latex(b) for b in bin_names]
    col_def1 = "|l|c|" + "c|" * len(bin_names)

    latex_t1 = "\\begin{table*}[t]\n\\centering\n"
    latex_t1 += f"\\begin{{tabular}}{{{col_def1}}}\n\\hline\n"
    latex_t1 += "\\textbf{Algorithm / Metric} & \\textbf{Source} & " + " & ".join(
        [f"\\textbf{{{b}}}" for b in header_bins]) + " \\\\\n\\hline\n"

    h_lens = [t1_data['Average Length'][b][0] for b in bin_names]
    g_lens = [t1_data['Average Length'][b][1] for b in bin_names]
    latex_t1 += "\\textbf{Avg. Text Length} & Human & " + " & ".join(h_lens) + " \\\\\n"
    latex_t1 += " & AI & " + " & ".join(g_lens) + " \\\\\n\\hline\n"

    for alg in algs_t1_sorted:
        display_alg = clean_name(alg)
        alg_clean = escape_latex(display_alg)
        h_comps = [t1_data[alg][b][0] for b in bin_names]
        g_comps = [t1_data[alg][b][1] for b in bin_names]

        latex_t1 += f"\\textbf{{{alg_clean}}} & Human & " + " & ".join(h_comps) + " \\\\\n"
        latex_t1 += " & AI & " + " & ".join(g_comps) + " \\\\\n\\hline\n"

    latex_t1 += "\\end{tabular}\n"
    latex_t1 += "\\caption{Average Text Length (bytes) and Compression Ratios in general (100\\%).}\n"
    latex_t1 += "\\label{tab:comp_ratios}\n\\end{table*}\n"

    col_def2 = "|l|l|c|" + "c|" * len(bin_names)
    num_data_cols = 3 + len(bin_names)

    latex_t2 = "\\begin{table*}[t]\n\\centering\n"
    latex_t2 += f"\\begin{{tabular}}{{{col_def2}}}\n\\hline\n"
    latex_t2 += "\\textbf{Algorithm} & \\textbf{Features} & \\textbf{Metric} & " + " & ".join(
        [f"\\textbf{{{b}}}" for b in header_bins]) + " \\\\\n\\hline\n"

    b_accs = [t2_data['Baseline']['Length Only'][b][0] for b in bin_names]
    b_f1s = [t2_data['Baseline']['Length Only'][b][1] for b in bin_names]

    latex_t2 += "\\textbf{Baseline} & Length Only & Acc & " + " & ".join(b_accs) + " \\\\\n"
    latex_t2 += " & & F1 & " + " & ".join(b_f1s) + " \\\\\n\\hline\n"

    for alg in algs_t2_sorted:
        display_alg = clean_name(alg)
        alg_clean = escape_latex(display_alg)

        c_accs = [t2_data[alg]['Comp Only'][b][0] for b in bin_names]
        c_f1s = [t2_data[alg]['Comp Only'][b][1] for b in bin_names]
        b_accs = [t2_data[alg]['Comp + Length'][b][0] for b in bin_names]
        b_f1s = [t2_data[alg]['Comp + Length'][b][1] for b in bin_names]

        latex_t2 += f"\\textbf{{{alg_clean}}} & Comp Only & Acc & " + " & ".join(c_accs) + " \\\\\n"
        latex_t2 += " & & F1 & " + " & ".join(c_f1s) + " \\\\\n"
        latex_t2 += f"\\cline{{2-{num_data_cols}}}\n"

        latex_t2 += " & Comp + Length & Acc & " + " & ".join(b_accs) + " \\\\\n"
        latex_t2 += " & & F1 & " + " & ".join(b_f1s) + " \\\\\n\\hline\n"

    latex_t2 += "\\end{tabular}\n"
    latex_t2 += "\\caption{Classification Performance. Models trained on just 0.1\\% of data.}\n"
    latex_t2 += "\\label{tab:class_perf}\n\\end{table*}\n"

    # ==============================================================
    # 3. GENERATE DATASET STATISTICS TABLE (Table 3)
    # ==============================================================
    latex_t3 = "\\begin{table}[h!]\n\\centering\n"
    latex_t3 += "\\begin{tabular}{|l|c|c|c|}\n\\hline\n"
    latex_t3 += "\\textbf{Length Bin} & \\textbf{Items per Class} & \\textbf{Avg Human Length} & \\textbf{Avg AI Length} \\\\\n\\hline\n"

    for b in bin_names:
        bin_clean = escape_latex(b)
        h_len = t1_data['Average Length'][b][0]
        g_len = t1_data['Average Length'][b][1]

        # Dynamic search for the number of items from the saved data.
        items_count = "N/A"
        if 'bin_counts' in data:
            items_count = data['bin_counts'].get(b, "N/A")
        elif 'Items per Class' in t1_data:
            items_count = t1_data['Items per Class'].get(b, "N/A")
        elif 'Count' in t1_data:
            items_count = t1_data['Count'].get(b, "N/A")

        latex_t3 += f"{bin_clean} & {items_count} & {h_len} & {g_len} \\\\\n"

    latex_t3 += "\\hline\n\\end{tabular}\n"
    # Adding sloppypar to the caption
    latex_t3 += "\\caption{\n\\begin{sloppypar}\nDataset Statistics. Data sources: reddit\\_eli5, open\\_qa, wiki\\_csai, finance, medicine, arxiv\\_csv\\_real, human, arxiv\\_csv\\_chatgpt, arxiv\\_csv\\_galactica, arxiv\\_csv\\_gpt2, ai\n\\end{sloppypar}\n}\n"
    latex_t3 += "\\label{tab:dataset_stats}\n\\end{table}\n"

    # ==============================================================
    # PRINT AND SAVE ALL TABLES
    # ==============================================================
    print("\n" + "=" * 60)
    print("LATEX TABLE 1: LENGTH & COMPRESSION RATIOS")
    print("=" * 60)
    print(latex_t1)

    print("\n" + "=" * 60)
    print("LATEX TABLE 2: CLASSIFICATION METRICS")
    print("=" * 60)
    print(latex_t2)

    print("\n" + "=" * 60)
    print("LATEX TABLE 3: DATASET STATISTICS")
    print("=" * 60)
    print(latex_t3)
    print("=" * 60 + "\n")

    t1_path = os.path.join(target_folder, 'table1_compression.tex')
    t2_path = os.path.join(target_folder, 'table2_classification.tex')
    t3_path = os.path.join(target_folder, 'table3_dataset_stats.tex')

    with open(t1_path, 'w', encoding='utf-8') as f:
        f.write(latex_t1)
    with open(t2_path, 'w', encoding='utf-8') as f:
        f.write(latex_t2)
    with open(t3_path, 'w', encoding='utf-8') as f:
        f.write(latex_t3)

    print(f"\nFiles successfully generated:\n- Tables: {target_folder}\n- Graphs: {graphs_folder}\n")


if __name__ == "__main__":
    main()