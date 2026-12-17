"""
ماژول برآورد نقطه‌ای، توزیع نمونه‌گیری، خطای استاندارد و فواصل اطمینان
(فاز سوم: تسک‌های ۱ تا ۴ — منطبق بر فصل‌های ۶، ۷ و ۸ کتاب ووناکات)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from typing import Tuple, Dict, List

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


# ==============================================================================
# تسک ۱: خلاصه پارامترهای جمعیت و برآوردگرهای نقطه‌ای نمونه
# ==============================================================================

def summarize_parameters_and_estimators(df_p2: pd.DataFrame) -> pd.DataFrame:
    """
    تسک ۱: محاسبه و راستی‌آزمایی برآوردهای نقطه‌ای و انحراف معیار نمونه‌ای (با مخرج n-1)
    برای کمیت‌های اصلی پژوهش در جمعیت تحلیلی نهایی (N = 4,655).
    """
    s_cd_log = df_p2["Log10_LBXBCD"].dropna()
    s_hgb = df_p2["LBXHGB"].dropna()
    s_ev_b = df_p2["Event_B_HighCd"].dropna()
    s_ev_c = df_p2["Event_C_ActiveCot"].dropna()

    g3 = df_p2.loc[df_p2["Smoking_Group"] == "3. Exclusive Cigarette", "Log10_LBXBCD"].dropna()
    g2 = df_p2.loc[df_p2["Smoking_Group"] == "2. Exclusive Vape", "Log10_LBXBCD"].dropna()

    p_g3 = float(df_p2.loc[df_p2["Smoking_Group"] == "3. Exclusive Cigarette", "Event_B_HighCd"].mean())
    p_g2 = float(df_p2.loc[df_p2["Smoking_Group"] == "2. Exclusive Vape", "Event_B_HighCd"].mean())

    rows = [
        {
            "Quantity": "Log10 Blood Cadmium Mean (Y1)",
            "Population_Parameter": "mu_Y1",
            "Sample_Estimator": "Sample Mean (Y1_bar)",
            "Valid_N": len(s_cd_log),
            "Point_Estimate": round(float(s_cd_log.mean()), 4),
            "Sample_SD (n-1)": round(float(s_cd_log.std(ddof=1)), 4),
            "Notes": f"Geometric Mean = {10 ** float(s_cd_log.mean()):.4f} ug/L"
        },
        {
            "Quantity": "High Blood Cadmium Proportion (B: >=0.5 ug/L)",
            "Population_Parameter": "pi_B",
            "Sample_Estimator": "Sample Proportion (p_hat_B)",
            "Valid_N": len(s_ev_b),
            "Point_Estimate": round(float(s_ev_b.mean()), 4),
            "Sample_SD (n-1)": round(float(s_ev_b.std(ddof=1)), 4),
            "Notes": f"Count = {int(s_ev_b.sum())} of {len(s_ev_b)}"
        },
        {
            "Quantity": "Blood Hemoglobin Mean (Y3, g/dL)",
            "Population_Parameter": "mu_Y3",
            "Sample_Estimator": "Sample Mean (Y3_bar)",
            "Valid_N": len(s_hgb),
            "Point_Estimate": round(float(s_hgb.mean()), 4),
            "Sample_SD (n-1)": round(float(s_hgb.std(ddof=1)), 4),
            "Notes": "Clinical physiological biomarker"
        },
        {
            "Quantity": "Active Nicotine Proportion (C: >=10 ng/mL)",
            "Population_Parameter": "pi_C",
            "Sample_Estimator": "Sample Proportion (p_hat_C)",
            "Valid_N": len(s_ev_c),
            "Point_Estimate": round(float(s_ev_c.mean()), 4),
            "Sample_SD (n-1)": round(float(s_ev_c.std(ddof=1)), 4),
            "Notes": f"Count = {int(s_ev_c.sum())} of {len(s_ev_c)}"
        },
        {
            "Quantity": "Mean Diff of Log10 Cadmium (Cig vs. Vape)",
            "Population_Parameter": "mu_G3 - mu_G2",
            "Sample_Estimator": "Y1_bar_G3 - Y1_bar_G2",
            "Valid_N": f"{len(g3)} vs {len(g2)}",
            "Point_Estimate": round(float(g3.mean() - g2.mean()), 4),
            "Sample_SD (n-1)": f"{g3.std(ddof=1):.4f} vs {g2.std(ddof=1):.4f}",
            "Notes": f"Geom Mean Ratio = {10 ** float(g3.mean() - g2.mean()):.2f}x"
        },
        {
            "Quantity": "Proportion Diff of High Cadmium (Cig vs. Vape)",
            "Population_Parameter": "pi_G3 - pi_G2",
            "Sample_Estimator": "p_hat_G3 - p_hat_G2",
            "Valid_N": f"{len(g3)} vs {len(g2)}",
            "Point_Estimate": round(p_g3 - p_g2, 4),
            "Sample_SD (n-1)": "Bernoulli",
            "Notes": f"{p_g3:.4f} - {p_g2:.4f}"
        }
    ]
    return pd.DataFrame(rows)


# ==============================================================================
# تسک ۲: توزیع نمونه‌گیری و خطای استاندارد (فصل ۶ ووناکات)
# ==============================================================================

def simulate_sampling_distributions(
    df_p2: pd.DataFrame,
    sample_sizes: List[int] = [30, 100, 300],
    n_reps: int = 2000,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Dict[int, np.ndarray]]]:
    """
    تسک ۲: شبیه‌سازی توزیع نمونه‌گیری (نمونه‌گیری با جایگذاری از چارچوب داده، مشابه مدل ظرف مهره‌ها
    در فصل ۶ ووناکات) برای دو آماره کلیدی:
      ۱) میانگین نمونه Y1 = Log10(LBXBCD)
      ۲) نسبت نمونه p_hat برای رویداد B (کادمیوم بالا)
    در سه اندازه نمونه n = 30, 100, 300 با B = 2000 تکرار.
    """
    rng = np.random.default_rng(seed)

    vals_mean = df_p2["Log10_LBXBCD"].dropna().to_numpy(dtype=float)
    true_mu = float(np.mean(vals_mean))
    true_sigma = float(np.std(vals_mean, ddof=0))

    vals_prop = df_p2["Event_B_HighCd"].dropna().to_numpy(dtype=float)
    true_pi = float(np.mean(vals_prop))

    rows = []
    sim_store: Dict[str, Dict[int, np.ndarray]] = {"mean": {}, "prop": {}}

    # شبیه‌سازی برای میانگین لگاریتم کادمیوم
    for n in sample_sizes:
        draws = rng.choice(vals_mean, size=(n_reps, n), replace=True)
        sample_means = draws.mean(axis=1)
        sim_store["mean"][n] = sample_means

        emp_mean = float(np.mean(sample_means))
        emp_se = float(np.std(sample_means, ddof=1))
        theo_se = true_sigma / np.sqrt(n)

        rows.append({
            "Statistic": "Sample Mean of Log10(LBXBCD)",
            "Sample_Size (n)": n,
            "Replications (B)": n_reps,
            "Reference_Param": round(true_mu, 4),
            "Mean_of_Sim_Stats": round(emp_mean, 4),
            "Empirical_SE (Sim SD)": round(emp_se, 4),
            "Theoretical_SE (Formula)": round(theo_se, 4),
            "SE_Ratio (Emp / Theo)": round(emp_se / theo_se, 3),
            "Sim_Min": round(float(sample_means.min()), 4),
            "Sim_Max": round(float(sample_means.max()), 4)
        })

    # شبیه‌سازی برای نسبت کادمیوم بالا
    for n in sample_sizes:
        draws = rng.choice(vals_prop, size=(n_reps, n), replace=True)
        sample_props = draws.mean(axis=1)
        sim_store["prop"][n] = sample_props

        emp_mean = float(np.mean(sample_props))
        emp_se = float(np.std(sample_props, ddof=1))
        theo_se = np.sqrt(true_pi * (1.0 - true_pi) / n)

        rows.append({
            "Statistic": "Sample Proportion of High Cadmium (B)",
            "Sample_Size (n)": n,
            "Replications (B)": n_reps,
            "Reference_Param": round(true_pi, 4),
            "Mean_of_Sim_Stats": round(emp_mean, 4),
            "Empirical_SE (Sim SD)": round(emp_se, 4),
            "Theoretical_SE (Formula)": round(theo_se, 4),
            "SE_Ratio (Emp / Theo)": round(emp_se / theo_se, 3),
            "Sim_Min": round(float(sample_props.min()), 4),
            "Sim_Max": round(float(sample_props.max()), 4)
        })

    return pd.DataFrame(rows), sim_store


def plot_sampling_distributions(
    df_p2: pd.DataFrame,
    sim_store: Dict[str, Dict[int, np.ndarray]],
    sample_sizes: List[int] = [30, 100, 300],
    output_dir: str = "figures"
) -> str:
    """
    نمودار تسک ۲: نمایش تغییرپذیری آماره از نمونه‌ای به نمونه دیگر و متمرکز شدن توزیع نمونه‌گیری
    پیرامون پارامتر با افزایش اندازه نمونه (کاهش خطای استاندارد به نسبت 1/sqrt(n)).
    """
    os.makedirs(output_dir, exist_ok=True)

    vals_mean = df_p2["Log10_LBXBCD"].dropna().to_numpy(dtype=float)
    true_mu = float(np.mean(vals_mean))
    true_sigma = float(np.std(vals_mean, ddof=0))

    vals_prop = df_p2["Event_B_HighCd"].dropna().to_numpy(dtype=float)
    true_pi = float(np.mean(vals_prop))

    colors = {30: "#e6550d", 100: "#3182bd", 300: "#2ca02c"}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # پنل A: توزیع نمونه‌گیری میانگین لگاریتم کادمیوم
    x_grid_m = np.linspace(true_mu - 0.25, true_mu + 0.25, 400)
    for n in sample_sizes:
        arr = sim_store["mean"][n]
        theo_se = true_sigma / np.sqrt(n)
        axes[0].hist(
            arr, bins=32, density=True, alpha=0.28, color=colors[n],
            edgecolor="none"
        )
        axes[0].plot(
            x_grid_m, stats.norm.pdf(x_grid_m, true_mu, theo_se),
            color=colors[n], linewidth=2.0,
            label=f"n = {n} (Emp SE = {np.std(arr, ddof=1):.4f}, Theo = {theo_se:.4f})"
        )
    axes[0].axvline(true_mu, color="black", linestyle="--", linewidth=1.4, label=f"Reference Mean = {true_mu:.4f}")
    axes[0].set_title("A. Sampling Distribution of Sample Mean (Log10 Cadmium)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Sample Mean of Log10 Blood Cadmium", fontsize=10)
    axes[0].set_ylabel("Probability Density", fontsize=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.3, loc="upper right")

    # پنل B: توزیع نمونه‌گیری نسبت کادمیوم بالا
    x_grid_p = np.linspace(max(0.0, true_pi - 0.22), min(1.0, true_pi + 0.25), 400)
    for n in sample_sizes:
        arr = sim_store["prop"][n]
        theo_se = np.sqrt(true_pi * (1.0 - true_pi) / n)
        axes[1].hist(
            arr, bins=26, density=True, alpha=0.28, color=colors[n],
            edgecolor="none"
        )
        axes[1].plot(
            x_grid_p, stats.norm.pdf(x_grid_p, true_pi, theo_se),
            color=colors[n], linewidth=2.0,
            label=f"n = {n} (Emp SE = {np.std(arr, ddof=1):.4f}, Theo = {theo_se:.4f})"
        )
    axes[1].axvline(true_pi, color="black", linestyle="--", linewidth=1.4, label=f"Reference Prop = {true_pi:.4f}")
    axes[1].set_title("B. Sampling Distribution of Sample Proportion (High Cadmium)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Sample Proportion of High Cadmium (LBXBCD >= 0.5)", fontsize=10)
    axes[1].set_ylabel("Probability Density", fontsize=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.3, loc="upper right")

    fig.suptitle("Sampling Variability and Standard Error Shrinkage Across Sample Sizes (B = 2,000 Replications)", fontsize=12.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "p3_fig1_sampling_dist.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    return out_path


# ==============================================================================
# تسک ۳: فاصله اطمینان برای یک پارامتر (فصل‌های ۷ و ۸ ووناکات)
# ==============================================================================

def compute_one_parameter_cis(df_p2: pd.DataFrame) -> pd.DataFrame:
    """
    تسک ۳: ساخت فاصله اطمینان استاندارد برای میانگین (فرمول 8-15 با توزیع t)
    و نسبت (فرمول 8-19 با تقریب نرمال) در سطح اطمینان 95% (و 99% جهت مقایسه دقت و اطمینان).
    """
    rows = []

    def _mean_ci(series: pd.Series, label: str, conf: float = 0.95, geom: bool = False):
        s = series.dropna().to_numpy(dtype=float)
        n = len(s)
        mean_val = float(np.mean(s))
        sd_val = float(np.std(s, ddof=1))
        se_val = sd_val / np.sqrt(n)
        alpha = 1.0 - conf
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        me = t_crit * se_val
        lo, hi = mean_val - me, mean_val + me

        extra = f"Geom CI: [{10**lo:.4f}, {10**hi:.4f}] ug/L" if geom else "---"
        rows.append({
            "Parameter": label,
            "Conf_Level": f"{int(conf*100)}%",
            "Method": "t-interval (Eq. 8-15)",
            "N": n,
            "Estimate": round(mean_val, 4),
            "SE": round(se_val, 4),
            "Crit_Val": round(t_crit, 4),
            "Margin_of_Error": round(me, 4),
            "CI_Lower": round(lo, 4),
            "CI_Upper": round(hi, 4),
            "CI_Width": round(hi - lo, 4),
            "Extra_Interpretation": extra
        })

    def _prop_ci(series: pd.Series, label: str, conf: float = 0.95):
        s = series.dropna().to_numpy(dtype=float)
        n = len(s)
        p_hat = float(np.mean(s))
        se_val = float(np.sqrt(p_hat * (1.0 - p_hat) / n))
        alpha = 1.0 - conf
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        me = z_crit * se_val
        lo, hi = p_hat - me, p_hat + me

        rows.append({
            "Parameter": label,
            "Conf_Level": f"{int(conf*100)}%",
            "Method": "Large-sample z (Eq. 8-19)",
            "N": n,
            "Estimate": round(p_hat, 4),
            "SE": round(se_val, 4),
            "Crit_Val": round(z_crit, 4),
            "Margin_of_Error": round(me, 4),
            "CI_Lower": round(lo, 4),
            "CI_Upper": round(hi, 4),
            "CI_Width": round(hi - lo, 4),
            "Extra_Interpretation": f"[{lo*100:.2f}%, {hi*100:.2f}%]"
        })

    _mean_ci(df_p2["Log10_LBXBCD"], "Mean of Log10 Blood Cadmium (mu_Y1)", conf=0.95, geom=True)
    _mean_ci(df_p2["Log10_LBXBCD"], "Mean of Log10 Blood Cadmium (mu_Y1)", conf=0.99, geom=True)
    _mean_ci(df_p2["LBXHGB"], "Mean of Blood Hemoglobin (mu_Y3, g/dL)", conf=0.95, geom=False)
    _prop_ci(df_p2["Event_B_HighCd"], "Proportion of High Blood Cadmium (pi_B)", conf=0.95)
    _prop_ci(df_p2["Event_B_HighCd"], "Proportion of High Blood Cadmium (pi_B)", conf=0.99)
    _prop_ci(df_p2["Event_C_ActiveCot"], "Proportion of Active Nicotine (pi_C)", conf=0.95)

    return pd.DataFrame(rows)


# ==============================================================================
# تسک ۴: مقایسه دو گروه مستقل — فاصله اطمینان تفاوت دو میانگین و دو نسبت
# ==============================================================================

def compute_two_group_cis(df_p2: pd.DataFrame, conf: float = 0.95) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    تسک ۴: محاسبه فاصله اطمینان ۹۵٪ برای:
      الف) تفاوت دو میانگین مستقل در نمونه‌های بزرگ (فرمول 8-6 ووناکات)
      ب) تفاوت دو نسبت مستقل در نمونه‌های بزرگ (فرمول 8-22 ووناکات)
    """
    z_crit = float(stats.norm.ppf(1.0 - (1.0 - conf) / 2.0))

    # --- بخش الف: تفاوت دو میانگین مستقل (Eq. 8-6) ---
    mean_pairs = [
        ("Log10_LBXBCD", "3. Exclusive Cigarette", "2. Exclusive Vape",
         "Log10 Cadmium: Exclusive Cig (G3) vs. Exclusive Vape (G2)", True),
        ("Log10_LBXBCD", "2. Exclusive Vape", "1. Non-Smoker",
         "Log10 Cadmium: Exclusive Vape (G2) vs. Non-Smoker (G1)", True),
        ("Log10_LBXCOT", "3. Exclusive Cigarette", "2. Exclusive Vape",
         "Log10 Cotinine: Exclusive Cig (G3) vs. Exclusive Vape (G2)", True),
        ("LBXHGB", "3. Exclusive Cigarette", "1. Non-Smoker",
         "Hemoglobin (g/dL): Exclusive Cig (G3) vs. Non-Smoker (G1)", False)
    ]

    mean_rows = []
    for col, g1_name, g2_name, label, is_log10 in mean_pairs:
        x1 = df_p2.loc[df_p2["Smoking_Group"] == g1_name, col].dropna().to_numpy(dtype=float)
        x2 = df_p2.loc[df_p2["Smoking_Group"] == g2_name, col].dropna().to_numpy(dtype=float)

        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))

        diff = m1 - m2
        se_diff = float(np.sqrt((s1 ** 2) / n1 + (s2 ** 2) / n2))
        me = z_crit * se_diff
        lo, hi = diff - me, diff + me
        contains_zero = (lo <= 0.0 <= hi)

        gmr_str = f"{10**diff:.2f}x [{10**lo:.2f}x, {10**hi:.2f}x]" if is_log10 else "---"

        mean_rows.append({
            "Comparison": label,
            "n1": n1,
            "n2": n2,
            "Mean_1 (SD_1)": f"{m1:.4f} ({s1:.4f})",
            "Mean_2 (SD_2)": f"{m2:.4f} ({s2:.4f})",
            "Diff (M1 - M2)": round(diff, 4),
            "SE_Diff": round(se_diff, 4),
            "CI_95_Lower": round(lo, 4),
            "CI_95_Upper": round(hi, 4),
            "Includes_Zero": contains_zero,
            "Geom_Mean_Ratio (95% CI)": gmr_str
        })
    df_mean_diffs = pd.DataFrame(mean_rows)

    # --- بخش ب: تفاوت دو نسبت مستقل (Eq. 8-22) ---
    prop_pairs = [
        ("Combustible (A) vs. Non-Combustible (A^c)",
         df_p2["Event_A_Combustible"] == 1, df_p2["Event_A_Combustible"] == 0),
        ("Exclusive Cig (G3) vs. Exclusive Vape (G2)",
         df_p2["Smoking_Group"] == "3. Exclusive Cigarette", df_p2["Smoking_Group"] == "2. Exclusive Vape"),
        ("Exclusive Vape (G2) vs. Non-Smoker (G1)",
         df_p2["Smoking_Group"] == "2. Exclusive Vape", df_p2["Smoking_Group"] == "1. Non-Smoker")
    ]

    prop_rows = []
    for label, mask1, mask2 in prop_pairs:
        y1 = df_p2.loc[mask1, "Event_B_HighCd"].to_numpy(dtype=float)
        y2 = df_p2.loc[mask2, "Event_B_HighCd"].to_numpy(dtype=float)

        n1, n2 = len(y1), len(y2)
        p1, p2 = float(np.mean(y1)), float(np.mean(y2))
        diff = p1 - p2
        se_diff = float(np.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2))
        me = z_crit * se_diff
        lo, hi = diff - me, diff + me

        prop_rows.append({
            "Comparison (Event B: High Cadmium)": label,
            "n1": n1,
            "n2": n2,
            "p1_hat": round(p1, 4),
            "p2_hat": round(p2, 4),
            "Diff (p1 - p2)": round(diff, 4),
            "SE_Diff": round(se_diff, 4),
            "CI_95_Lower": round(lo, 4),
            "CI_95_Upper": round(hi, 4),
            "Includes_Zero": (lo <= 0.0 <= hi)
        })
    df_prop_diffs = pd.DataFrame(prop_rows)

    return df_mean_diffs, df_prop_diffs
