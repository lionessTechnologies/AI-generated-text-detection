import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from scipy.stats import linregress


def clean_name(text):
    text = str(text)
    idx = text.upper().find("(LLM")
    if idx != -1:
        text = text[:idx]
    return text.strip()


def escape_latex(text):
    """ Escapes characters for LaTeX formatting """
    return text.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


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

    alg_results = data['alg_results']

    if alg_results:
        print("\nGenerating summary scatter plots...")

        # --- Data Extraction ---
        x_vals = [res['avg_comp'] for res in alg_results]
        labels = [clean_name(res['alg']) for res in alg_results]

        y_acc = [res['acc_b'] for res in alg_results]
        y_f1 = [res['f1_b'] for res in alg_results]
        y_acc_c = [res['acc_c'] for res in alg_results]
        y_f1_c = [res['f1_c'] for res in alg_results]

        # Convert to Numpy Arrays
        x_arr = np.array(x_vals)
        y_acc_arr = np.array(y_acc)
        y_f1_arr = np.array(y_f1)
        y_acc_c_arr = np.array(y_acc_c)
        y_f1_c_arr = np.array(y_f1_c)

        x_range = max(x_vals) - min(x_vals) if x_vals else 10
        x_margin = x_range * 0.15 if x_range > 0 else 10
        x_min_limit = max(0, min(x_vals) - x_margin)
        x_max_limit = max(x_vals) + x_margin

        # Continuous X for trendlines
        line_x = np.linspace(x_min_limit, x_max_limit, 100)
        bbox_props = dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9)

        # ==============================================================
        # FIGURE 1: ACCURACY & F1 FOR (COMP + LENGTH)
        # ==============================================================
        fig_both, (ax_acc, ax_f1) = plt.subplots(2, 1, figsize=(10, 12))

        # --- Plot 1: Accuracy (Comp + Length) - TOP ---
        ax_acc.scatter(x_vals, y_acc, color='royalblue', s=120, alpha=0.7, edgecolors='black', zorder=5)
        slope_acc, intercept_acc, r_value_acc, _, _ = linregress(x_arr, y_acc_arr)
        r_squared_acc = r_value_acc ** 2
        ax_acc.plot(line_x, slope_acc * line_x + intercept_acc, color='gray', linestyle='--', alpha=0.6, zorder=1)

        ax_acc.text(0.95, 0.05, f"$R^2 = {r_squared_acc:.4f}$", transform=ax_acc.transAxes, fontsize=11,
                    verticalalignment='bottom', horizontalalignment='right', bbox=bbox_props, zorder=6)

        texts_acc = [ax_acc.text(x_vals[i],
                                 y_acc[i] - 0.03 if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[i].upper() else
                                 y_acc[i] + 0.03, labels[i], fontsize=11, ha='center',
                                 va='top' if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[i].upper() else 'bottom',
                                 zorder=6) for i in range(len(labels))]
        adjust_text(texts_acc, x=x_vals, y=y_acc, ax=ax_acc, force_points=(3.0, 3.5), force_text=(1.5, 3.0),
                    expand_points=(2.5, 2.5))

        ax_acc.set_title('Accuracy (Comp + Length) vs. Average Compression Ratio', fontsize=14, fontweight='bold')
        ax_acc.set_xlabel('Average Compression Ratio (%)', fontsize=12)
        ax_acc.set_ylabel('Accuracy', fontsize=12)
        ax_acc.set_xlim(x_min_limit, x_max_limit)
        ax_acc.set_ylim(0, 1)
        ax_acc.grid(True, linestyle='--', alpha=0.6)

        # --- Plot 2: F1 Score (Comp + Length) - BOTTOM ---
        ax_f1.scatter(x_vals, y_f1, color='forestgreen', s=120, alpha=0.7, edgecolors='black', zorder=5)
        slope_f1, intercept_f1, r_value_f1, _, _ = linregress(x_arr, y_f1_arr)
        r_squared_f1 = r_value_f1 ** 2
        ax_f1.plot(line_x, slope_f1 * line_x + intercept_f1, color='gray', linestyle='--', alpha=0.6, zorder=1)

        ax_f1.text(0.95, 0.05, f"$R^2 = {r_squared_f1:.4f}$", transform=ax_f1.transAxes, fontsize=11,
                   verticalalignment='bottom', horizontalalignment='right', bbox=bbox_props, zorder=6)

        texts_f1 = [ax_f1.text(x_vals[i],
                               y_f1[i] - 0.03 if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[i].upper() else y_f1[
                                                                                                                     i] + 0.03,
                               labels[i], fontsize=11, ha='center',
                               va='top' if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[i].upper() else 'bottom',
                               zorder=6) for i in range(len(labels))]
        adjust_text(texts_f1, x=x_vals, y=y_f1, ax=ax_f1, force_points=(3.0, 3.5), force_text=(1.5, 3.0),
                    expand_points=(2.5, 2.5))

        ax_f1.set_title('F1 Score (Comp + Length) vs. Average Compression Ratio', fontsize=14, fontweight='bold')
        ax_f1.set_xlabel('Average Compression Ratio (%)', fontsize=12)
        ax_f1.set_ylabel('F1 Score', fontsize=12)
        ax_f1.set_xlim(x_min_limit, x_max_limit)
        ax_f1.set_ylim(0, 1)
        ax_f1.grid(True, linestyle='--', alpha=0.6)

        fig_both.tight_layout(pad=3.0)
        both_save_path = os.path.join(graphs_folder, '00_PERFORMANCE_VS_COMPRESSION_BOTH.png')
        fig_both.savefig(both_save_path, dpi=200, bbox_inches='tight')
        plt.close(fig_both)
        print(f"- Saved (Comp + Length) graph at: {both_save_path}")

        # ==============================================================
        # FIGURE 2: ACCURACY & F1 FOR (COMP ONLY)
        # ==============================================================
        fig_comp, (ax_acc_c, ax_f1_c) = plt.subplots(2, 1, figsize=(10, 12))

        # --- Plot 3: Accuracy (Comp Only) - TOP ---
        ax_acc_c.scatter(x_vals, y_acc_c, color='royalblue', s=120, alpha=0.7, edgecolors='black', zorder=5)
        slope_acc_c, intercept_acc_c, r_value_acc_c, _, _ = linregress(x_arr, y_acc_c_arr)
        r_squared_acc_c = r_value_acc_c ** 2
        ax_acc_c.plot(line_x, slope_acc_c * line_x + intercept_acc_c, color='gray', linestyle='--', alpha=0.6, zorder=1)

        ax_acc_c.text(0.95, 0.05, f"$R^2 = {r_squared_acc_c:.4f}$", transform=ax_acc_c.transAxes, fontsize=11,
                      verticalalignment='bottom', horizontalalignment='right', bbox=bbox_props, zorder=6)

        texts_acc_c = [ax_acc_c.text(x_vals[i], y_acc_c[i] - 0.03 if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[
            i].upper() else y_acc_c[i] + 0.03, labels[i], fontsize=11, ha='center',
                                     va='top' if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[
                                         i].upper() else 'bottom', zorder=6) for i in range(len(labels))]
        adjust_text(texts_acc_c, x=x_vals, y=y_acc_c, ax=ax_acc_c, force_points=(3.0, 3.5), force_text=(1.5, 3.0),
                    expand_points=(2.5, 2.5))

        ax_acc_c.set_title('Accuracy (Comp Only) vs. Average Compression Ratio', fontsize=14, fontweight='bold')
        ax_acc_c.set_xlabel('Average Compression Ratio (%)', fontsize=12)
        ax_acc_c.set_ylabel('Accuracy', fontsize=12)
        ax_acc_c.set_xlim(x_min_limit, x_max_limit)
        ax_acc_c.set_ylim(0, 1)
        ax_acc_c.grid(True, linestyle='--', alpha=0.6)

        # --- Plot 4: F1 Score (Comp Only) - BOTTOM ---
        ax_f1_c.scatter(x_vals, y_f1_c, color='forestgreen', s=120, alpha=0.7, edgecolors='black', zorder=5)
        slope_f1_c, intercept_f1_c, r_value_f1_c, _, _ = linregress(x_arr, y_f1_c_arr)
        r_squared_f1_c = r_value_f1_c ** 2
        ax_f1_c.plot(line_x, slope_f1_c * line_x + intercept_f1_c, color='gray', linestyle='--', alpha=0.6, zorder=1)

        ax_f1_c.text(0.95, 0.05, f"$R^2 = {r_squared_f1_c:.4f}$", transform=ax_f1_c.transAxes, fontsize=11,
                     verticalalignment='bottom', horizontalalignment='right', bbox=bbox_props, zorder=6)

        texts_f1_c = [ax_f1_c.text(x_vals[i],
                                   y_f1_c[i] - 0.03 if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[i].upper() else
                                   y_f1_c[i] + 0.03, labels[i], fontsize=11, ha='center',
                                   va='top' if 'QWEN' in labels[i].upper() or 'ZSTD' in labels[i].upper() else 'bottom',
                                   zorder=6) for i in range(len(labels))]
        adjust_text(texts_f1_c, x=x_vals, y=y_f1_c, ax=ax_f1_c, force_points=(3.0, 3.5), force_text=(1.5, 3.0),
                    expand_points=(2.5, 2.5))

        ax_f1_c.set_title('F1 Score (Comp Only) vs. Average Compression Ratio', fontsize=14, fontweight='bold')
        ax_f1_c.set_xlabel('Average Compression Ratio (%)', fontsize=12)
        ax_f1_c.set_ylabel('F1 Score', fontsize=12)
        ax_f1_c.set_xlim(x_min_limit, x_max_limit)
        ax_f1_c.set_ylim(0, 1)
        ax_f1_c.grid(True, linestyle='--', alpha=0.6)

        fig_comp.tight_layout(pad=3.0)
        comp_save_path = os.path.join(graphs_folder, '00_PERFORMANCE_VS_COMPRESSION_COMP_ONLY.png')
        fig_comp.savefig(comp_save_path, dpi=200, bbox_inches='tight')
        plt.close(fig_comp)
        print(f"- Saved (Comp Only) graph at: {comp_save_path}")

        # ==============================================================
        # GENERATE IEEE LATEX TABLE (WITH R^2 & DETAILED COMPRESSION)
        # ==============================================================
        print("\nGenerating IEEE LaTeX Table...")

        # Sort results by average compression ratio (ascending)
        sorted_results = sorted(alg_results, key=lambda x: x['avg_comp'])

        # --- Find the best results to highlight (BOLD) ---
        # For compression: minimum is best
        best_avg_comp = min(res.get('avg_comp', 100.0) for res in sorted_results)
        best_gpt_comp = min(res.get('gpt_comp', 100.0) for res in sorted_results)
        best_human_comp = min(res.get('human_comp', 100.0) for res in sorted_results)

        # For Accuracy and F1: maximum is best
        best_acc_c = max(res.get('acc_c', 0.0) for res in sorted_results)
        best_f1_c = max(res.get('f1_c', 0.0) for res in sorted_results)
        best_acc_b = max(res.get('acc_b', 0.0) for res in sorted_results)
        best_f1_b = max(res.get('f1_b', 0.0) for res in sorted_results)

        # Create the table header without a caption at the top (as requested)
        latex_str = r"""\begin{table*}[t]
\centering
\renewcommand{\arraystretch}{1.4}
\setlength{\tabcolsep}{14pt}
\begin{tabular}{l ccc cc cc}
\toprule
\multirow{2}{*}{\textbf{Algorithm}} & \multicolumn{3}{c}{\textbf{Compression Ratio (\%)}} & \multicolumn{2}{c}{\textbf{Comp Only}} & \multicolumn{2}{c}{\textbf{Comp + Length}} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}
 & \textbf{Avg} & \textbf{GPT} & \textbf{Human} & \textbf{Accuracy} & \textbf{F1 Score} & \textbf{Accuracy} & \textbf{F1 Score} \\
\midrule
"""
        eps = 1e-6  # Margin of error for comparing floating-point numbers

        for res in sorted_results:
            alg_name = escape_latex(clean_name(res['alg']))

            # Extract data from the dictionary
            comp = res.get('avg_comp', 0.0)
            gpt_comp = res.get('gpt_comp', 0.0)
            human_comp = res.get('human_comp', 0.0)

            acc_c = res.get('acc_c', 0.0)
            f1_c = res.get('f1_c', 0.0)
            acc_b = res.get('acc_b', 0.0)
            f1_b = res.get('f1_b', 0.0)

            # Basic text formatting
            str_comp = f"{comp:.1f}"
            str_gpt = f"{gpt_comp:.1f}"
            str_human = f"{human_comp:.1f}"
            str_acc_c = f"{acc_c:.3f}"
            str_f1_c = f"{f1_c:.3f}"
            str_acc_b = f"{acc_b:.3f}"
            str_f1_b = f"{f1_b:.3f}"

            # Check if the current value is the best - if so, add BOLD
            if abs(comp - best_avg_comp) < eps:
                str_comp = f"\\textbf{{{str_comp}}}"
            if abs(gpt_comp - best_gpt_comp) < eps:
                str_gpt = f"\\textbf{{{str_gpt}}}"
            if abs(human_comp - best_human_comp) < eps:
                str_human = f"\\textbf{{{str_human}}}"

            if abs(acc_c - best_acc_c) < eps:
                str_acc_c = f"\\textbf{{{str_acc_c}}}"
            if abs(f1_c - best_f1_c) < eps:
                str_f1_c = f"\\textbf{{{str_f1_c}}}"
            if abs(acc_b - best_acc_b) < eps:
                str_acc_b = f"\\textbf{{{str_acc_b}}}"
            if abs(f1_b - best_f1_b) < eps:
                str_f1_b = f"\\textbf{{{str_f1_b}}}"

            latex_str += f"{alg_name} & {str_comp} & {str_gpt} & {str_human} & {str_acc_c} & {str_f1_c} & {str_acc_b} & {str_f1_b} \\\\\n"

        # Add the R^2 row at the end, and close the table with the caption and label placed at the bottom!
        latex_str += r"""\midrule
\multicolumn{4}{l}{\textbf{$R^2$ Correlation (Metric vs. Avg. Comp)}} & \textbf{""" + f"{r_squared_acc_c:.4f}" + r"""} & \textbf{""" + f"{r_squared_f1_c:.4f}" + r"""} & \textbf{""" + f"{r_squared_acc:.4f}" + r"""} & \textbf{""" + f"{r_squared_f1:.4f}" + r"""} \\
\bottomrule
\end{tabular}
\caption{Classification Performance vs. Compression Ratio}
\label{tab:performance_compression}
\end{table*}
"""

        print("--- LaTeX Output ---")
        print(latex_str)
        print("--------------------")

        latex_save_path = os.path.join(graphs_folder, '00_IEEE_RESULTS_TABLE.tex')
        with open(latex_save_path, 'w', encoding='utf-8') as f:
            f.write(latex_str)
        print(f"- Saved LaTeX table at: {latex_save_path}")


if __name__ == "__main__":
    main()