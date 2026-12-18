"""
ماژول الزامات ویژه مسیر الف (NHANES) در فاز سوم:
  - الزام الف-۱ (تسک ۱۰): برآورد جمعیتی وزن‌دار و فاصله اطمینان با حجم نمونه مؤثر (n_eff)
  - الزام الف-۲ (تسک ۱۱): مقایسه جامع دو گروه (آزمون، فاصله اطمینان تفاوت و اندازه اثر)
  - الزام الف-۳ (تسک ۱۲): مقایسه چندگروه و تعیین محل دقیق تفاوت با تصحیح بونفرونی
(منطبق بر فصل‌های ۵، ۸، ۹ و ۱۰ کتاب ووناکات)
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from typing import Tuple, Dict

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

GROUP_ORDER = [
    "1. Non-Smoker",
    "2. Exclusive Vape",
    "3. Exclusive Cigarette",
    "4. Dual User"
]


def _format_pval(p: float) -> str:
    """قالب‌بندی خوانا و استاندارد مقدار p-value."""
    if p < 1e-4:
        return "< 0.0001"
    return f"{p:.4f}"


def _effective_sample_size(w: np.ndarray) -> float:
    """
    محاسبه حجم نمونه مؤثر (Kish's Effective Sample Size):
    n_eff = (sum(w))^2 / sum(w^2)
    برآمده مستقیم از فرمول واریانس ترکیب خطی Var(sum a_i X_i) = sigma^2 * sum(a_i^2)
    در فصل پنجم کتاب ووناکات با ضرایب نرمال‌شده a_i = w_i / sum(w).
    """
    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w ** 2))
    return (w_sum ** 2) / w_sq_sum


def _weighted_mean_sd_neff(x: np.ndarray, w: np.ndarray) -> Tuple[float, float, float]:
    """محاسبه میانگین وزن‌دار، انحراف معیار وزن‌دار و حجم نمونه مؤثر."""
    w_sum = float(np.sum(w))
    mean_w = float(np.sum(w * x) / w_sum)
    n_eff = _effective_sample_size(w)
    var_w = float(np.sum(w * ((x - mean_w) ** 2)) / w_sum) * (n_eff / (n_eff - 1.0))
    return mean_w, float(np.sqrt(var_w)), n_eff


# ==============================================================================
# الزام الف-۱ (تسک ۱۰): برآورد جمعیتی وزن‌دار و فاصله اطمینان با WTPH2YR
# ==============================================================================

def compute_weighted_population_cis(
    df_p2: pd.DataFrame,
    conf: float = 0.95
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    الزام الف-۱: مقایسه برآورد نقطه‌ای، خطای استاندارد و فاصله اطمینان ۹۵٪
    در دو حالت خام (بدون وزن) و وزن‌دار جمعیتی (WTPH2YR با حجم نمونه مؤثر n_eff).
    """
    z_crit = float(stats.norm.ppf(1.0 - (1.0 - conf) / 2.0))

    rows = []

    # الف) میانگین‌های کمی
    mean_specs = [
        ("Log10_LBXBCD", "Mean of Log10 Blood Cadmium (Y1)", True),
        ("LBXHGB", "Mean of Blood Hemoglobin (Y3, g/dL)", False)
    ]
    for col, label, is_log10 in mean_specs:
        sub = df_p2[[col, "WTPH2YR"]].dropna()
        x = sub[col].to_numpy(dtype=float)
        w = sub["WTPH2YR"].to_numpy(dtype=float)

        # حالت خام (بدون وزن)
        n_raw = len(x)
        m_unw = float(np.mean(x))
        sd_unw = float(np.std(x, ddof=1))
        se_unw = sd_unw / np.sqrt(n_raw)
        t_unw = float(stats.t.ppf(1.0 - (1.0 - conf) / 2.0, df=n_raw - 1))
        lo_unw, hi_unw = m_unw - t_unw * se_unw, m_unw + t_unw * se_unw

        # حالت وزن‌دار با n_eff
        m_w, sd_w, n_eff = _weighted_mean_sd_neff(x, w)
        se_w = sd_w / np.sqrt(n_eff)
        t_w = float(stats.t.ppf(1.0 - (1.0 - conf) / 2.0, df=n_eff - 1.0))
        lo_w, hi_w = m_w - t_w * se_w, m_w + t_w * se_w

        extra_unw = f"Geom: {10**m_unw:.4f} [{10**lo_unw:.4f}, {10**hi_unw:.4f}]" if is_log10 else "---"
        extra_w = f"Geom: {10**m_w:.4f} [{10**lo_w:.4f}, {10**hi_w:.4f}]" if is_log10 else "---"

        rows.append({
            "Parameter": label,
            "Type": "Mean",
            "N_Raw": n_raw,
            "n_eff": round(n_eff, 1),
            "Unw_Est": round(m_unw, 4),
            "Unw_SE": round(se_unw, 4),
            "Unw_95_CI": f"[{lo_unw:.4f}, {hi_unw:.4f}]",
            "W_Est": round(m_w, 4),
            "W_SE": round(se_w, 4),
            "W_95_CI": f"[{lo_w:.4f}, {hi_w:.4f}]",
            "Shift (W - Unw)": round(m_w - m_unw, 4),
            "SE_Ratio (W/Unw)": round(se_w / se_unw, 2),
            "Extra_Unw": extra_unw,
            "Extra_Weighted": extra_w,
            "_unw_lo": lo_unw, "_unw_hi": hi_unw, "_w_lo": lo_w, "_w_hi": hi_w
        })

    # ب) نسبت‌های دودویی
    prop_specs = [
        ("Event_B_HighCd", None, "Proportion of High Blood Cadmium (B: >=0.5 ug/L)"),
        ("Event_C_ActiveCot", None, "Proportion of Active Nicotine (C: >=10 ng/mL)"),
        ("Smoking_Group", "2. Exclusive Vape", "Proportion of Exclusive Vape Users (G2)")
    ]
    w_all = df_p2["WTPH2YR"].to_numpy(dtype=float)
    n_raw_all = len(df_p2)
    n_eff_all = _effective_sample_size(w_all)

    for col, target_val, label in prop_specs:
        if target_val is None:
            ind = df_p2[col].to_numpy(dtype=float)
        else:
            ind = (df_p2[col] == target_val).to_numpy(dtype=float)

        # حالت خام
        p_unw = float(np.mean(ind))
        se_unw = float(np.sqrt(p_unw * (1.0 - p_unw) / n_raw_all))
        lo_unw, hi_unw = p_unw - z_crit * se_unw, p_unw + z_crit * se_unw

        # حالت وزن‌دار با n_eff
        p_w = float(np.sum(w_all * ind) / np.sum(w_all))
        se_w = float(np.sqrt(p_w * (1.0 - p_w) / n_eff_all))
        lo_w, hi_w = p_w - z_crit * se_w, p_w + z_crit * se_w

        rows.append({
            "Parameter": label,
            "Type": "Proportion",
            "N_Raw": n_raw_all,
            "n_eff": round(n_eff_all, 1),
            "Unw_Est": round(p_unw, 4),
            "Unw_SE": round(se_unw, 4),
            "Unw_95_CI": f"[{lo_unw:.4f}, {hi_unw:.4f}]",
            "W_Est": round(p_w, 4),
            "W_SE": round(se_w, 4),
            "W_95_CI": f"[{lo_w:.4f}, {hi_w:.4f}]",
            "Shift (W - Unw)": round(p_w - p_unw, 4),
            "SE_Ratio (W/Unw)": round(se_w / se_unw, 2),
            "Extra_Unw": f"[{lo_unw*100:.2f}%, {hi_unw*100:.2f}%]",
            "Extra_Weighted": f"[{lo_w*100:.2f}%, {hi_w*100:.2f}%]",
            "_unw_lo": lo_unw, "_unw_hi": hi_unw, "_w_lo": lo_w, "_w_hi": hi_w
        })

    df_weighted_cis = pd.DataFrame(rows)

    # جدول تشخیصی ویژگی‌های وزن و حجم نمونه مؤثر (در کل نمونه و چهار گروه)
    neff_rows = []
    for name, sub in [("Overall Analytic Cohort", df_p2)] + [
        (g, df_p2[df_p2["Smoking_Group"] == g]) for g in GROUP_ORDER
    ]:
        w_sub = sub["WTPH2YR"].to_numpy(dtype=float)
        n_s = len(w_sub)
        ne_s = _effective_sample_size(w_sub)
        neff_rows.append({
            "Cohort_or_Group": name,
            "Raw_N": n_s,
            "Effective_n (n_eff)": round(ne_s, 1),
            "Efficiency_Ratio (n_eff / N %)": round((ne_s / n_s) * 100, 2),
            "Weight_Deff (N / n_eff)": round(n_s / ne_s, 2)
        })
    df_neff_diag = pd.DataFrame(neff_rows)

    return df_weighted_cis, df_neff_diag


def plot_weighted_vs_unweighted_ci(
    df_weighted_cis: pd.DataFrame,
    output_dir: str = "figures"
) -> str:
    """
    نمودار الزام الف-۱: مقایسه بصری فاصله اطمینان ۹۵٪ خام در برابر وزن‌دار (WTPH2YR با n_eff)
      پنل A: میانگین هندسی کادمیوم خون (ug/L) و میانگین هموگلوبین خون (g/dL)
      پنل B: درصدهای کلیدی جامعه (کادمیوم بالا B، نیکوتین فعال C و انحصاری ویپ G2)
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # پنل A: مقایسه میانگین هندسی کادمیوم (خام در برابر وزن‌دار)
    row_cd = df_weighted_cis.iloc[0]
    gm_unw = 10 ** row_cd["Unw_Est"]
    gm_unw_lo, gm_unw_hi = 10 ** row_cd["_unw_lo"], 10 ** row_cd["_unw_hi"]
    gm_w = 10 ** row_cd["W_Est"]
    gm_w_lo, gm_w_hi = 10 ** row_cd["_w_lo"], 10 ** row_cd["_w_hi"]

    y_pos_a = [1, 0]
    axes[0].errorbar(
        gm_unw, y_pos_a[0], xerr=[[gm_unw - gm_unw_lo], [gm_unw_hi - gm_unw]],
        fmt="o", color="#7f7f7f", ecolor="#7f7f7f", elinewidth=2.5, capsize=7, markersize=8,
        label=f"Unweighted (N=4,655): {gm_unw:.4f} [{gm_unw_lo:.4f}, {gm_unw_hi:.4f}]"
    )
    axes[0].errorbar(
        gm_w, y_pos_a[1], xerr=[[gm_w - gm_w_lo], [gm_w_hi - gm_w]],
        fmt="s", color="#d95f02", ecolor="#d95f02", elinewidth=2.5, capsize=7, markersize=8,
        label=f"Weighted WTPH2YR (n_eff={row_cd['n_eff']:.0f}): {gm_w:.4f} [{gm_w_lo:.4f}, {gm_w_hi:.4f}]"
    )
    axes[0].set_yticks(y_pos_a)
    axes[0].set_yticklabels(["Unweighted\nSample", "Weighted\nPopulation"], fontsize=9.8)
    axes[0].set_ylim(-0.7, 1.7)
    axes[0].set_xlabel("Geometric Mean of Blood Cadmium (ug/L)", fontsize=10)
    axes[0].set_title("A. Blood Cadmium Geometric Mean (95% CI)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.3, loc="lower right")

    # پنل B: مقایسه نسبت‌های جمعیتی (%)
    prop_df = df_weighted_cis[df_weighted_cis["Type"] == "Proportion"].reset_index(drop=True)
    short_names = ["High Cadmium\n(Event B)", "Active Nicotine\n(Event C)", "Exclusive Vape\n(Group G2)"]
    y_base = np.arange(len(prop_df))
    offset = 0.14

    for idx, row in prop_df.iterrows():
        u_est, u_lo, u_hi = row["Unw_Est"] * 100, row["_unw_lo"] * 100, row["_unw_hi"] * 100
        w_est, w_lo, w_hi = row["W_Est"] * 100, row["_w_lo"] * 100, row["_w_hi"] * 100

        axes[1].errorbar(
            u_est, y_base[idx] + offset, xerr=[[u_est - u_lo], [u_hi - u_est]],
            fmt="o", color="#7f7f7f", ecolor="#7f7f7f", elinewidth=2.2, capsize=5, markersize=7,
            label="Unweighted Sample (95% CI)" if idx == 0 else None
        )
        axes[1].errorbar(
            w_est, y_base[idx] - offset, xerr=[[w_est - w_lo], [w_hi - w_est]],
            fmt="s", color="#2b5c8f", ecolor="#2b5c8f", elinewidth=2.2, capsize=5, markersize=7,
            label="Weighted WTPH2YR (95% CI, n_eff)" if idx == 0 else None
        )

    axes[1].set_yticks(y_base)
    axes[1].set_yticklabels(short_names, fontsize=9.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Estimated Prevalence (%)", fontsize=10)
    axes[1].set_title("B. Key Population Prevalences (Unweighted vs. Weighted 95% CI)", fontsize=11, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Unweighted Sample vs. Weighted Population Estimates and 95% CIs (NHANES 2021-2023)", fontsize=12.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "p3_fig4_weighted_ci_comparison.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    return out_path


# ==============================================================================
# الزام الف-۲ (تسک ۱۱): مقایسه جامع دو گروه (آزمون، فاصله اطمینان و اندازه اثر)
# ==============================================================================

def compute_focused_two_group_comparison(df_p2: pd.DataFrame, conf: float = 0.95) -> pd.DataFrame:
    """
    الزام الف-۲: گزارش جامع مقایسه دو گروه (آزمون، فاصله اطمینان ۹۵٪ تفاوت و اندازه اثر)
    در هر دو حالت خام و وزن‌دار (با WTPH2YR و n_eff هر گروه) برای مقایسه‌های کانونی پژوهش:
      ۱) کانونی اصلی (میانگین Log10 کادمیوم): سیگار انحصاری (G3) در برابر ویپ انحصاری (G2)
      ۲) کانونی اصلی (نسبت کادمیوم بالا B): سیگار انحصاری (G3) در برابر ویپ انحصاری (G2)
      ۳) مقایسه مکمل ۱ (میانگین Log10 کادمیوم): ویپ انحصاری (G2) در برابر غیرسیگاری (G1)
      ۴) مقایسه مکمل ۲ (میانگین Log10 کادمیوم): سیگار انحصاری (G3) در برابر مصرف دوگانه (G4)
    """
    z_crit = float(stats.norm.ppf(1.0 - (1.0 - conf) / 2.0))
    rows = []

    mean_pairs = [
        ("Primary (Mean): Excl. Cig (G3) vs. Excl. Vape (G2)", "3. Exclusive Cigarette", "2. Exclusive Vape"),
        ("Contrast 1 (Mean): Excl. Vape (G2) vs. Non-Smoker (G1)", "2. Exclusive Vape", "1. Non-Smoker"),
        ("Contrast 2 (Mean): Excl. Cig (G3) vs. Dual User (G4)", "3. Exclusive Cigarette", "4. Dual User")
    ]

    for label, g1_name, g2_name in mean_pairs:
        s1_df = df_p2.loc[df_p2["Smoking_Group"] == g1_name, ["Log10_LBXBCD", "WTPH2YR"]].dropna()
        s2_df = df_p2.loc[df_p2["Smoking_Group"] == g2_name, ["Log10_LBXBCD", "WTPH2YR"]].dropna()

        x1, w1 = s1_df["Log10_LBXBCD"].to_numpy(dtype=float), s1_df["WTPH2YR"].to_numpy(dtype=float)
        x2, w2 = s2_df["Log10_LBXBCD"].to_numpy(dtype=float), s2_df["WTPH2YR"].to_numpy(dtype=float)

        # --- نسخه خام (هم‌تراز دقیق با تسک‌های ۴، ۵ و ۹) ---
        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        sd1, sd2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
        diff = m1 - m2
        se_diff = float(np.sqrt((sd1 ** 2) / n1 + (sd2 ** 2) / n2))
        lo, hi = diff - z_crit * se_diff, diff + z_crit * se_diff
        t_res = stats.ttest_ind(x1, x2, equal_var=False)
        sp = float(np.sqrt(((n1 - 1) * (sd1 ** 2) + (n2 - 1) * (sd2 ** 2)) / (n1 + n2 - 2)))
        d_val = diff / sp

        rows.append({
            "Comparison": label,
            "Mode": "Unweighted",
            "n1 / n2": f"{n1} / {n2}",
            "Est1 / Est2": f"{m1:.4f} / {m2:.4f}",
            "Diff": round(diff, 4),
            "SE_Diff": round(se_diff, 4),
            "CI_95": f"[{lo:.4f}, {hi:.4f}]",
            "Test_Stat": round(float(t_res.statistic), 3),
            "p_value": _format_pval(float(t_res.pvalue)),
            "Effect_Size": f"d = {d_val:+.3f} | GMR = {10**diff:.2f}x [{10**lo:.2f}x, {10**hi:.2f}x]"
        })

        # --- نسخه وزن‌دار با WTPH2YR و n_eff هر گروه ---
        mw1, sdw1, ne1 = _weighted_mean_sd_neff(x1, w1)
        mw2, sdw2, ne2 = _weighted_mean_sd_neff(x2, w2)
        diff_w = mw1 - mw2
        se_diff_w = float(np.sqrt((sdw1 ** 2) / ne1 + (sdw2 ** 2) / ne2))
        lo_w, hi_w = diff_w - z_crit * se_diff_w, diff_w + z_crit * se_diff_w
        z_stat_w = diff_w / se_diff_w
        p_val_w = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat_w))))
        sp_w = float(np.sqrt(((ne1 - 1.0) * (sdw1 ** 2) + (ne2 - 1.0) * (sdw2 ** 2)) / (ne1 + ne2 - 2.0)))
        d_val_w = diff_w / sp_w

        rows.append({
            "Comparison": label,
            "Mode": "Weighted (n_eff)",
            "n1 / n2": f"{ne1:.1f} / {ne2:.1f}",
            "Est1 / Est2": f"{mw1:.4f} / {mw2:.4f}",
            "Diff": round(diff_w, 4),
            "SE_Diff": round(se_diff_w, 4),
            "CI_95": f"[{lo_w:.4f}, {hi_w:.4f}]",
            "Test_Stat": round(z_stat_w, 3),
            "p_value": _format_pval(p_val_w),
            "Effect_Size": f"d = {d_val_w:+.3f} | GMR = {10**diff_w:.2f}x [{10**lo_w:.2f}x, {10**hi_w:.2f}x]"
        })

    # مقایسه کانونی روی نسبت کادمیوم بالای خون (رویداد B): سیگار انحصاری در برابر ویپ انحصاری
    b1_df = df_p2.loc[df_p2["Smoking_Group"] == "3. Exclusive Cigarette", ["Event_B_HighCd", "WTPH2YR"]]
    b2_df = df_p2.loc[df_p2["Smoking_Group"] == "2. Exclusive Vape", ["Event_B_HighCd", "WTPH2YR"]]
    y1, w1 = b1_df["Event_B_HighCd"].to_numpy(dtype=float), b1_df["WTPH2YR"].to_numpy(dtype=float)
    y2, w2 = b2_df["Event_B_HighCd"].to_numpy(dtype=float), b2_df["WTPH2YR"].to_numpy(dtype=float)

    # خام
    n1, n2 = len(y1), len(y2)
    p1, p2 = float(np.mean(y1)), float(np.mean(y2))
    diff_p = p1 - p2
    se_ci_p = float(np.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2))
    lo_p, hi_p = diff_p - z_crit * se_ci_p, diff_p + z_crit * se_ci_p
    p_pool = (y1.sum() + y2.sum()) / (n1 + n2)
    z_p = diff_p / float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    pval_p = float(2.0 * (1.0 - stats.norm.cdf(abs(z_p))))

    rows.append({
        "Comparison": "Primary (Prop B): Excl. Cig (G3) vs. Excl. Vape (G2)",
        "Mode": "Unweighted",
        "n1 / n2": f"{n1} / {n2}",
        "Est1 / Est2": f"{p1:.4f} / {p2:.4f}",
        "Diff": round(diff_p, 4),
        "SE_Diff": round(se_ci_p, 4),
        "CI_95": f"[{lo_p:.4f}, {hi_p:.4f}]",
        "Test_Stat": round(z_p, 3),
        "p_value": _format_pval(pval_p),
        "Effect_Size": f"RD = +{diff_p*100:.2f}% | RR = {p1/p2:.2f}x"
    })

    # وزن‌دار
    ne1, ne2 = _effective_sample_size(w1), _effective_sample_size(w2)
    pw1 = float(np.sum(w1 * y1) / np.sum(w1))
    pw2 = float(np.sum(w2 * y2) / np.sum(w2))
    diff_pw = pw1 - pw2
    se_ci_pw = float(np.sqrt(pw1 * (1.0 - pw1) / ne1 + pw2 * (1.0 - pw2) / ne2))
    lo_pw, hi_pw = diff_pw - z_crit * se_ci_pw, diff_pw + z_crit * se_ci_pw
    z_pw = diff_pw / se_ci_pw
    pval_pw = float(2.0 * (1.0 - stats.norm.cdf(abs(z_pw))))

    rows.append({
        "Comparison": "Primary (Prop B): Excl. Cig (G3) vs. Excl. Vape (G2)",
        "Mode": "Weighted (n_eff)",
        "n1 / n2": f"{ne1:.1f} / {ne2:.1f}",
        "Est1 / Est2": f"{pw1:.4f} / {pw2:.4f}",
        "Diff": round(diff_pw, 4),
        "SE_Diff": round(se_ci_pw, 4),
        "CI_95": f"[{lo_pw:.4f}, {hi_pw:.4f}]",
        "Test_Stat": round(z_pw, 3),
        "p_value": _format_pval(pval_pw),
        "Effect_Size": f"RD = +{diff_pw*100:.2f}% | RR = {pw1/pw2:.2f}x"
    })

    return pd.DataFrame(rows)


# ==============================================================================
# الزام الف-۳ (تسک ۱۲): مقایسه چندگروه — مقایسه‌های زوجی با تصحیح بونفرونی
# ==============================================================================

def run_bonferroni_pairwise_comparisons(
    df_p2: pd.DataFrame,
    outcome_col: str = "Log10_LBXBCD",
    alpha_family: float = 0.05
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    الزام الف-۳: پس از آزمون جامع ANOVA یک‌طرفه (وجود تفاوت کلی)، انجام تمامی
    m = 6 مقایسه زوجی میان چهار گروه دخانیات با استفاده از واریانس درون‌گروهی MSW
    (مطابق فصل ۱۰ ووناکات) و تصحیح ساده بونفرونی:
      alpha_adj = alpha_family / 6 = 0.008333
      p_bonf = min(6 * p_raw, 1.0)
      بازه اطمینان هم‌زمان 99.17% برای هر جفت
    """
    sub = df_p2[["Smoking_Group", outcome_col]].dropna()
    group_arrays = {
        g: sub.loc[sub["Smoking_Group"] == g, outcome_col].to_numpy(dtype=float)
        for g in GROUP_ORDER
    }

    n_total = len(sub)
    k = len(GROUP_ORDER)
    df_w = n_total - k
    ssw = float(sum(np.sum((arr - float(np.mean(arr))) ** 2) for arr in group_arrays.values()))
    msw = ssw / df_w

    pairs = list(combinations(GROUP_ORDER, 2))
    m_pairs = len(pairs)  # 6 جفت
    alpha_adj = alpha_family / m_pairs
    t_crit_bonf = float(stats.t.ppf(1.0 - alpha_adj / 2.0, df=df_w))

    is_log10 = outcome_col.startswith("Log10_")
    rows = []
    for g_a, g_b in pairs:
        arr_a, arr_b = group_arrays[g_a], group_arrays[g_b]
        n_a, n_b = len(arr_a), len(arr_b)
        m_a, m_b = float(np.mean(arr_a)), float(np.mean(arr_b))

        # ترتیب نمایش به صورت (گروه دوم - گروه اول) برای خوانایی بهتر جهش نسبت به غیرسیگاری
        diff = m_b - m_a
        se_pooled = float(np.sqrt(msw * (1.0 / n_a + 1.0 / n_b)))
        t_stat = diff / se_pooled
        p_raw = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df_w)))
        p_bonf = min(p_raw * m_pairs, 1.0)

        lo_bonf = diff - t_crit_bonf * se_pooled
        hi_bonf = diff + t_crit_bonf * se_pooled

        gmr_str = f"{10**diff:.2f}x [{10**lo_bonf:.2f}x, {10**hi_bonf:.2f}x]" if is_log10 else "---"

        rows.append({
            "Pair (Group B - Group A)": f"{g_b} vs. {g_a}",
            "Diff (B - A)": round(diff, 4),
            "SE_Pooled (MSW)": round(se_pooled, 4),
            "t_Stat": round(t_stat, 3),
            "p_raw": _format_pval(p_raw),
            "p_bonf (x6)": _format_pval(p_bonf),
            "Bonf_99.17%_CI": f"[{lo_bonf:.4f}, {hi_bonf:.4f}]",
            "GMR (Simul. CI)": gmr_str,
            "Significant (Bonf 0.05)": "Yes" if p_bonf < alpha_family else "No"
        })

    meta = {
        "N": n_total,
        "df_within": df_w,
        "MSW": round(msw, 4),
        "m_pairs": m_pairs,
        "alpha_adj": round(alpha_adj, 4),
        "t_crit_bonf": round(t_crit_bonf, 4)
    }
    return pd.DataFrame(rows), meta
