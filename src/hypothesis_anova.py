"""
ماژول آزمون فرض، تفسیر p-value، فاصله اطمینان Bootstrap صدکی ساده،
تحلیل واریانس یک‌طرفه (ANOVA) و اندازه‌های اثر
(فاز سوم: تسک‌های ۵ تا ۹ — منطبق بر فصل‌های ۸، ۹ و ۱۰ کتاب ووناکات)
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

GROUP_ORDER = [
    "1. Non-Smoker",
    "2. Exclusive Vape",
    "3. Exclusive Cigarette",
    "4. Dual User"
]


def _format_pval(p: float) -> str:
    """قالب‌بندی خوانا و استاندارد مقدار p-value برای جداول."""
    if p < 1e-4:
        return "< 0.0001"
    return f"{p:.4f}"


# ==============================================================================
# تسک ۵، ۶ و ۹: آزمون‌های فرض دو گروه مستقل و اندازه‌های اثر
# ==============================================================================

def run_hypothesis_tests_and_effects(
    df_p2: pd.DataFrame,
    alpha: float = 0.05
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    تسک‌های ۵، ۶ و ۹: اجرای ۵ آزمون فرض استاندارد دوطرفه (در سطح alpha = 0.05)
    همراه با اندازه‌های اثر ساده و استاندارد (Cohen's d، نسبت میانگین هندسی،
    تفاوت و نسبت خطر).
      آزمون ۱: میانگین Log10(LBXBCD) — سیگار انحصاری (G3) در برابر ویپ انحصاری (G2)
      آزمون ۲: میانگین Log10(LBXCOT) — سیگار انحصاری (G3) در برابر ویپ انحصاری (G2)
      آزمون ۳: میانگین Log10(LBXBCD) — ویپ انحصاری (G2) در برابر غیرسیگاری (G1)
      آزمون ۴ (نسبت): نسبت کادمیوم بالا (B) — سیگار احتراقی (A) در برابر غیراحتراقی (A^c)
      آزمون ۵ (شاهد اهمیت عملی): میانگین سلنیوم خون (LBXBSE) — سیگار انحصاری (G3) در برابر غیرسیگاری (G1)
    """
    mean_specs = [
        ("Test 1", "Log10_LBXBCD", "3. Exclusive Cigarette", "2. Exclusive Vape",
         "Log10 Cadmium: Exclusive Cig (G3) vs. Exclusive Vape (G2)", True),
        ("Test 2", "Log10_LBXCOT", "3. Exclusive Cigarette", "2. Exclusive Vape",
         "Log10 Cotinine: Exclusive Cig (G3) vs. Exclusive Vape (G2)", True),
        ("Test 3", "Log10_LBXBCD", "2. Exclusive Vape", "1. Non-Smoker",
         "Log10 Cadmium: Exclusive Vape (G2) vs. Non-Smoker (G1)", True),
        ("Test 5 (Practicality Check)", "LBXBSE", "3. Exclusive Cigarette", "1. Non-Smoker",
         "Blood Selenium (ug/L): Exclusive Cig (G3) vs. Non-Smoker (G1)", False)
    ]

    mean_rows = []
    for test_id, col, g1_name, g2_name, desc, is_log10 in mean_specs:
        x1 = df_p2.loc[df_p2["Smoking_Group"] == g1_name, col].dropna().to_numpy(dtype=float)
        x2 = df_p2.loc[df_p2["Smoking_Group"] == g2_name, col].dropna().to_numpy(dtype=float)

        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))

        diff = m1 - m2
        se_diff = float(np.sqrt((s1 ** 2) / n1 + (s2 ** 2) / n2))

        # آزمون t دو نمونه مستقل بدون فرض برابری واریانس (هم‌تراز با SE تسک ۴)
        t_res = stats.ttest_ind(x1, x2, equal_var=False)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)

        # انحراف معیار ادغام‌شده (معادله 8-16 ووناکات) برای محاسبه Cohen's d
        sp = float(np.sqrt(((n1 - 1) * (s1 ** 2) + (n2 - 1) * (s2 ** 2)) / (n1 + n2 - 2)))
        cohens_d = diff / sp

        # دسته‌بندی رایج بزرگی اثر کوهن
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            d_label = "Negligible (<0.2)"
        elif abs_d < 0.5:
            d_label = "Small (0.2-0.5)"
        elif abs_d < 0.8:
            d_label = "Medium (0.5-0.8)"
        else:
            d_label = "Large (>=0.8)"

        extra_eff = f"GMR = {10 ** diff:.2f}x" if is_log10 else f"Rel Diff = {(diff / m2) * 100:+.2f}%"

        mean_rows.append({
            "Test_ID": test_id,
            "Comparison": desc,
            "n1 / n2": f"{n1} / {n2}",
            "Mean1 / Mean2": f"{m1:.4f} / {m2:.4f}",
            "Diff (M1 - M2)": round(diff, 4),
            "SE_Diff": round(se_diff, 4),
            "t_Stat": round(t_stat, 3),
            "p_value_Exact": p_val,
            "p_value": _format_pval(p_val),
            "Decision (alpha=0.05)": "Reject H0" if p_val < alpha else "Fail to Reject H0",
            "Cohens_d": round(cohens_d, 3),
            "Effect_Magnitude": d_label,
            "Practical_Effect": extra_eff
        })

    df_mean_tests = pd.DataFrame(mean_rows)

    # --- آزمون ۴: آزمون z دو نسبت مستقل با نسبت ادغام‌شده تحت فرض صفر ---
    prop_specs = [
        ("Test 4 (Primary)", "Combustible (A) vs. Non-Combustible (A^c)",
         df_p2["Event_A_Combustible"] == 1, df_p2["Event_A_Combustible"] == 0),
        ("Test 4b (Subgroup)", "Exclusive Cig (G3) vs. Exclusive Vape (G2)",
         df_p2["Smoking_Group"] == "3. Exclusive Cigarette", df_p2["Smoking_Group"] == "2. Exclusive Vape")
    ]

    prop_rows = []
    for test_id, desc, m1_mask, m2_mask in prop_specs:
        y1 = df_p2.loc[m1_mask, "Event_B_HighCd"].to_numpy(dtype=float)
        y2 = df_p2.loc[m2_mask, "Event_B_HighCd"].to_numpy(dtype=float)

        n1, n2 = len(y1), len(y2)
        k1, k2 = int(y1.sum()), int(y2.sum())
        p1, p2 = k1 / n1, k2 / n2

        # تحت فرض صفر (pi1 = pi2)، برآورد نسبت ادغام‌شده محاسبه می‌شود
        p_pool = (k1 + k2) / (n1 + n2)
        se_null = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
        z_stat = (p1 - p2) / se_null
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

        risk_diff = p1 - p2
        risk_ratio = p1 / p2 if p2 > 0 else np.nan

        prop_rows.append({
            "Test_ID": test_id,
            "Comparison (Event B: High Cadmium)": desc,
            "n1 / n2": f"{n1} / {n2}",
            "p1_hat / p2_hat": f"{p1:.4f} / {p2:.4f}",
            "p_pooled": round(p_pool, 4),
            "SE_under_H0": round(se_null, 4),
            "z_Stat": round(z_stat, 3),
            "p_value": _format_pval(p_val),
            "Decision (alpha=0.05)": "Reject H0" if p_val < alpha else "Fail to Reject H0",
            "Risk_Diff (RD)": round(risk_diff, 4),
            "Risk_Ratio (RR)": round(risk_ratio, 2)
        })

    df_prop_tests = pd.DataFrame(prop_rows)
    return df_mean_tests, df_prop_tests


# ==============================================================================
# تسک ۷: فاصله اطمینان Bootstrap صدکی ساده و مقایسه با روش تحلیلی استاندارد
# ==============================================================================

def compute_bootstrap_cis(
    df_p2: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    تسک ۷: ساخت فاصله اطمینان ۹۵٪ به روش Bootstrap صدکی ساده (Percentile: صدک‌های 2.5 و 97.5)
    برای کمیت‌های نامتقارن یا فاقد فرمول تحلیلی ساده روی کادمیوم خام (LBXBCD) و مقایسه با روش استاندارد t:
      ۱) میانگین کادمیوم خام در کل نمونه تحلیلی (N=4,655) — مقایسه با بازه t
      ۲) میانگین کادمیوم خام در زیرگروه چوله مصرف دوگانه (G4, n=103) — مقایسه با بازه t
      ۳) میانه کادمیوم خام در کل نمونه تحلیلی (N=4,655) — فاقد فرمول ساده تحلیلی
      ۴) نسبت میانه‌های کادمیوم خام سیگار انحصاری به ویپ انحصاری — کمیت غیرخطی دوگروهی
    """
    rng = np.random.default_rng(seed)

    cd_all = df_p2["LBXBCD"].dropna().to_numpy(dtype=float)
    cd_dual = df_p2.loc[df_p2["Smoking_Group"] == "4. Dual User", "LBXBCD"].dropna().to_numpy(dtype=float)
    cd_cig = df_p2.loc[df_p2["Smoking_Group"] == "3. Exclusive Cigarette", "LBXBCD"].dropna().to_numpy(dtype=float)
    cd_vape = df_p2.loc[df_p2["Smoking_Group"] == "2. Exclusive Vape", "LBXBCD"].dropna().to_numpy(dtype=float)

    # بازنمونه‌گیری با جایگذاری (B = 2,000 تکرار)
    boot_mean_all = np.empty(n_boot, dtype=float)
    boot_med_all = np.empty(n_boot, dtype=float)
    boot_mean_dual = np.empty(n_boot, dtype=float)
    boot_med_ratio = np.empty(n_boot, dtype=float)

    n_all, n_dual, n_cig, n_vape = len(cd_all), len(cd_dual), len(cd_cig), len(cd_vape)

    for b in range(n_boot):
        s_all = rng.choice(cd_all, size=n_all, replace=True)
        boot_mean_all[b] = np.mean(s_all)
        boot_med_all[b] = np.median(s_all)

        s_dual = rng.choice(cd_dual, size=n_dual, replace=True)
        boot_mean_dual[b] = np.mean(s_dual)

        s_cig = rng.choice(cd_cig, size=n_cig, replace=True)
        s_vape = rng.choice(cd_vape, size=n_vape, replace=True)
        boot_med_ratio[b] = np.median(s_cig) / np.median(s_vape)

    def _std_t_ci(arr: np.ndarray) -> Tuple[float, float, float]:
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        t_c = float(stats.t.ppf(0.975, df=len(arr) - 1))
        return m - t_c * se, m + t_c * se, se

    rows = []

    # ۱. میانگین کل کادمیوم خام
    est1 = float(np.mean(cd_all))
    b_lo1, b_hi1 = np.percentile(boot_mean_all, [2.5, 97.5])
    t_lo1, t_hi1, t_se1 = _std_t_ci(cd_all)
    rows.append({
        "Quantity (Raw LBXBCD)": "Overall Mean (ug/L, N=4,655)",
        "Point_Estimate": round(est1, 4),
        "Data_Skewness": round(float(stats.skew(cd_all, bias=False)), 2),
        "Boot_SE": round(float(np.std(boot_mean_all, ddof=1)), 4),
        "Boot_95_CI": f"[{b_lo1:.4f}, {b_hi1:.4f}]",
        "Boot_Width": round(float(b_hi1 - b_lo1), 4),
        "Standard_t_SE": round(t_se1, 4),
        "Standard_t_95_CI": f"[{t_lo1:.4f}, {t_hi1:.4f}]",
        "Standard_t_Width": round(t_hi1 - t_lo1, 4),
        "Boot_Dist_Skew": round(float(stats.skew(boot_mean_all, bias=False)), 3)
    })

    # ۲. میانگین کادمیوم خام در گروه مصرف دوگانه (G4, n=103)
    est2 = float(np.mean(cd_dual))
    b_lo2, b_hi2 = np.percentile(boot_mean_dual, [2.5, 97.5])
    t_lo2, t_hi2, t_se2 = _std_t_ci(cd_dual)
    rows.append({
        "Quantity (Raw LBXBCD)": "Dual User Mean (ug/L, n=103)",
        "Point_Estimate": round(est2, 4),
        "Data_Skewness": round(float(stats.skew(cd_dual, bias=False)), 2),
        "Boot_SE": round(float(np.std(boot_mean_dual, ddof=1)), 4),
        "Boot_95_CI": f"[{b_lo2:.4f}, {b_hi2:.4f}]",
        "Boot_Width": round(float(b_hi2 - b_lo2), 4),
        "Standard_t_SE": round(t_se2, 4),
        "Standard_t_95_CI": f"[{t_lo2:.4f}, {t_hi2:.4f}]",
        "Standard_t_Width": round(t_hi2 - t_lo2, 4),
        "Boot_Dist_Skew": round(float(stats.skew(boot_mean_dual, bias=False)), 3)
    })

    # ۳. میانه کل کادمیوم خام
    est3 = float(np.median(cd_all))
    b_lo3, b_hi3 = np.percentile(boot_med_all, [2.5, 97.5])
    rows.append({
        "Quantity (Raw LBXBCD)": "Overall Median (ug/L, N=4,655)",
        "Point_Estimate": round(est3, 4),
        "Data_Skewness": round(float(stats.skew(cd_all, bias=False)), 2),
        "Boot_SE": round(float(np.std(boot_med_all, ddof=1)), 4),
        "Boot_95_CI": f"[{b_lo3:.4f}, {b_hi3:.4f}]",
        "Boot_Width": round(float(b_hi3 - b_lo3), 4),
        "Standard_t_SE": np.nan,
        "Standard_t_95_CI": "No simple formula",
        "Standard_t_Width": np.nan,
        "Boot_Dist_Skew": round(float(stats.skew(boot_med_all, bias=False)), 3)
    })

    # ۴. نسبت میانه‌های کادمیوم خام (سیگار انحصاری به ویپ انحصاری)
    est4 = float(np.median(cd_cig) / np.median(cd_vape))
    b_lo4, b_hi4 = np.percentile(boot_med_ratio, [2.5, 97.5])
    rows.append({
        "Quantity (Raw LBXBCD)": "Median Ratio: Cig (G3) / Vape (G2)",
        "Point_Estimate": round(est4, 4),
        "Data_Skewness": np.nan,
        "Boot_SE": round(float(np.std(boot_med_ratio, ddof=1)), 4),
        "Boot_95_CI": f"[{b_lo4:.4f}, {b_hi4:.4f}]",
        "Boot_Width": round(float(b_hi4 - b_lo4), 4),
        "Standard_t_SE": np.nan,
        "Standard_t_95_CI": "No simple formula",
        "Standard_t_Width": np.nan,
        "Boot_Dist_Skew": round(float(stats.skew(boot_med_ratio, bias=False)), 3)
    })

    boot_store = {
        "boot_mean_all": boot_mean_all,
        "boot_med_all": boot_med_all,
        "boot_mean_dual": boot_mean_dual,
        "boot_med_ratio": boot_med_ratio,
        "t_ci_dual": np.array([t_lo2, t_hi2]),
        "est_dual": np.array([est2]),
        "est_ratio": np.array([est4])
    }

    return pd.DataFrame(rows), boot_store


def plot_bootstrap_vs_t(
    boot_store: Dict[str, np.ndarray],
    output_dir: str = "figures"
) -> str:
    """
    نمودار تسک ۷:
      پنل A: توزیع بوت‌استرپ میانگین کادمیوم خام در گروه مصرف دوگانه (n=103) همراه با مقایسه بازه صدکی و بازه استاندارد t
      پنل B: توزیع بوت‌استرپ نسبت میانه‌های کادمیوم خام (سیگار انحصاری به ویپ انحصاری) با بازه ۹۵٪ صدکی
    """
    os.makedirs(output_dir, exist_ok=True)

    b_dual = boot_store["boot_mean_dual"]
    t_lo, t_hi = boot_store["t_ci_dual"]
    est_dual = float(boot_store["est_dual"][0])
    b_lo_d, b_hi_d = np.percentile(b_dual, [2.5, 97.5])

    b_ratio = boot_store["boot_med_ratio"]
    est_ratio = float(boot_store["est_ratio"][0])
    b_lo_r, b_hi_r = np.percentile(b_ratio, [2.5, 97.5])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1))

    # پنل A: مقایسه Bootstrap صدکی و روش t در گروه چوله Dual User
    axes[0].hist(b_dual, bins=35, density=True, color="#6baed6", alpha=0.72, edgecolor="black", linewidth=0.45)
    axes[0].axvline(est_dual, color="black", linestyle="-", linewidth=1.6, label=f"Sample Mean = {est_dual:.3f}")
    axes[0].axvline(b_lo_d, color="darkred", linestyle="--", linewidth=1.8, label=f"Bootstrap 95% CI [{b_lo_d:.3f}, {b_hi_d:.3f}]")
    axes[0].axvline(b_hi_d, color="darkred", linestyle="--", linewidth=1.8)
    axes[0].axvline(t_lo, color="#2ca02c", linestyle=":", linewidth=2.1, label=f"Standard t 95% CI [{t_lo:.3f}, {t_hi:.3f}]")
    axes[0].axvline(t_hi, color="#2ca02c", linestyle=":", linewidth=2.1)
    axes[0].set_title("A. Bootstrap vs. Standard t CI: Raw Cadmium Mean (Dual Users, n=103)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Bootstrap Sample Mean of Raw Cadmium (ug/L)", fontsize=10)
    axes[0].set_ylabel("Density", fontsize=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.3, loc="upper right")

    # پنل B: نسبت میانه‌های سیگار به ویپ
    axes[1].hist(b_ratio, bins=35, density=True, color="#fd8d3c", alpha=0.72, edgecolor="black", linewidth=0.45)
    axes[1].axvline(est_ratio, color="black", linestyle="-", linewidth=1.6, label=f"Observed Ratio = {est_ratio:.2f}x")
    axes[1].axvline(b_lo_r, color="darkred", linestyle="--", linewidth=1.8, label=f"Bootstrap 95% CI [{b_lo_r:.2f}x, {b_hi_r:.2f}x]")
    axes[1].axvline(b_hi_r, color="darkred", linestyle="--", linewidth=1.8)
    axes[1].set_title("B. Percentile Bootstrap CI: Median Cadmium Ratio (Cig / Vape)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Ratio of Medians (Exclusive Cigarette / Exclusive Vape)", fontsize=10)
    axes[1].set_ylabel("Density", fontsize=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Percentile Bootstrap Confidence Intervals (B = 2,000 Replications, Raw Blood Cadmium)", fontsize=12.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "p3_fig2_bootstrap_vs_t.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    return out_path


# ==============================================================================
# تسک ۸ و ۹: تحلیل واریانس یک‌طرفه استاندارد (فصل ۱۰ ووناکات) و بررسی پیش‌فرض‌ها
# ==============================================================================

def run_one_way_anova_suite(df_p2: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    تسک ۸ و ۹: اجرای ANOVA یک‌طرفه استاندارد (فصل ۱۰ ووناکات: SSB, SSW, SST, MSB, MSW, F, R^2)
    روی چهار گروه مصرف دخانیات برای:
      - پاسخ اصلی: Log10_LBXBCD (لگاریتم کادمیوم خون)
      - پاسخ‌های مکمل: Log10_LBXCOT (لگاریتم کوتینین) و LBXWBCSI (شمارش گلبول سفید)
    به همراه جدول بررسی ساده پیش‌فرض‌ها (مقایسه SD گروه‌ها و شکل پسماندها).
    """
    def _anova_components(col: str) -> Dict[str, object]:
        sub = df_p2[["Smoking_Group", col]].dropna()
        groups = [
            sub.loc[sub["Smoking_Group"] == g, col].to_numpy(dtype=float)
            for g in GROUP_ORDER
        ]
        n_total = len(sub)
        k = len(groups)
        grand_mean = float(sub[col].mean())

        # محاسبه مستقیم مطابق فرمول‌های فصل ۱۰ کتاب ووناکات
        ssb = float(sum(len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups))
        ssw = float(sum(np.sum((g - float(np.mean(g))) ** 2) for g in groups))
        sst = ssb + ssw

        df_b = k - 1
        df_w = n_total - k
        msb = ssb / df_b
        msw = ssw / df_w
        f_stat = msb / msw
        p_val = float(1.0 - stats.f.cdf(f_stat, df_b, df_w))
        r_squared = ssb / sst

        # راستی‌آزمایی با تابع استاندارد scipy
        f_check, _ = stats.f_oneway(*groups)
        assert np.isclose(f_stat, f_check, rtol=1e-6), f"عدم تطابق محاسبه F برای {col}"

        # محاسبه پسماندها (Y_ij - Y_bar_j) و نسبت بیشینه به کمینه SD گروه‌ها
        sds = [float(np.std(g, ddof=1)) for g in groups]
        sd_ratio = max(sds) / min(sds)
        residuals = np.concatenate([g - float(np.mean(g)) for g in groups])

        return {
            "col": col, "N": n_total, "k": k,
            "SSB": ssb, "SSW": ssw, "SST": sst,
            "df_b": df_b, "df_w": df_w, "df_t": n_total - 1,
            "MSB": msb, "MSW": msw, "F": f_stat, "p_val": p_val,
            "R2": r_squared, "sd_ratio": sd_ratio, "sds": sds,
            "residuals": residuals, "groups": groups
        }

    res_cd = _anova_components("Log10_LBXBCD")
    res_cot = _anova_components("Log10_LBXCOT")
    res_wbc = _anova_components("LBXWBCSI")

    # ۱. جدول کلاسیک کامل ANOVA برای پاسخ اصلی (Log10_LBXBCD) مطابق فصل ۱۰ ووناکات
    df_anova_primary_table = pd.DataFrame([
        {
            "Source_of_Variation": "Between Groups (Smoking_Group)",
            "SS": round(res_cd["SSB"], 4),
            "df": res_cd["df_b"],
            "MS": round(res_cd["MSB"], 4),
            "F_Stat": round(res_cd["F"], 2),
            "p_value": _format_pval(res_cd["p_val"])
        },
        {
            "Source_of_Variation": "Within Groups (Error / Residual)",
            "SS": round(res_cd["SSW"], 4),
            "df": res_cd["df_w"],
            "MS": round(res_cd["MSW"], 4),
            "F_Stat": np.nan,
            "p_value": "---"
        },
        {
            "Source_of_Variation": "Total",
            "SS": round(res_cd["SST"], 4),
            "df": res_cd["df_t"],
            "MS": np.nan,
            "F_Stat": np.nan,
            "p_value": "---"
        }
    ])

    # ۲. خلاصه مقایسه‌ای ANOVA و اندازه اثر R^2 برای هر سه متغیر پاسخ
    summary_rows = []
    for label, res in [
        ("Log10 Blood Cadmium (Primary)", res_cd),
        ("Log10 Serum Cotinine (Nicotine)", res_cot),
        ("White Blood Cell Count (LBXWBCSI)", res_wbc)
    ]:
        resid = res["residuals"]
        summary_rows.append({
            "Outcome": label,
            "Valid_N": res["N"],
            "df_Between / df_Within": f"{res['df_b']} / {res['df_w']}",
            "F_Stat": round(res["F"], 2),
            "p_value": _format_pval(res["p_val"]),
            "R_Squared (SSB/SST)": round(res["R2"], 4),
            "Variance_Explained (%)": round(res["R2"] * 100, 2),
            "Max/Min_SD_Ratio": round(res["sd_ratio"], 2),
            "Residual_Skewness": round(float(stats.skew(resid, bias=False)), 3)
        })
    df_anova_summary = pd.DataFrame(summary_rows)

    # ۳. جدول آماره‌های درون‌گروهی برای بررسی پیش‌فرض همگنی واریانس در Log10_LBXBCD
    grp_rows = []
    for g_name, g_arr in zip(GROUP_ORDER, res_cd["groups"]):
        n_g = len(g_arr)
        m_g = float(np.mean(g_arr))
        sd_g = float(np.std(g_arr, ddof=1))
        se_g = sd_g / np.sqrt(n_g)
        t_c = float(stats.t.ppf(0.975, df=n_g - 1))
        grp_rows.append({
            "Smoking_Group": g_name,
            "n": n_g,
            "Mean_Log10Cd": round(m_g, 4),
            "SD_Log10Cd": round(sd_g, 4),
            "SE": round(se_g, 4),
            "CI_95_Lower": round(m_g - t_c * se_g, 4),
            "CI_95_Upper": round(m_g + t_c * se_g, 4),
            "Geom_Mean (ug/L)": round(10 ** m_g, 4)
        })
    df_group_stats = pd.DataFrame(grp_rows)

    return df_anova_primary_table, df_anova_summary, df_group_stats, res_cd["residuals"]


def plot_anova_groups_and_residuals(
    df_group_stats: pd.DataFrame,
    residuals: np.ndarray,
    output_dir: str = "figures"
) -> str:
    """
    نمودار تسک ۸ (سه‌پنلی):
      پنل A: میانگین لگاریتم کادمیوم خون همراه با بازه اطمینان ۹۵٪ در هر چهار گروه دخانیات
      پنل B: هیستوگرام پسماندهای ANOVA همراه با منحنی نرمال مرجع (بررسی پیش‌فرض نرمالیته)
      پنل C: نمودار Q-Q پسماندهای ANOVA
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # پنل A: میانگین و بازه اطمینان ۹۵٪ گروه‌ها
    x = np.arange(len(df_group_stats))
    means = df_group_stats["Mean_Log10Cd"].to_numpy()
    err_lo = means - df_group_stats["CI_95_Lower"].to_numpy()
    err_hi = df_group_stats["CI_95_Upper"].to_numpy() - means
    short_labels = ["1. Non-\nSmoker", "2. Excl.\nVape", "3. Excl.\nCig", "4. Dual\nUser"]
    colors = ["#7f7f7f", "#2ca02c", "#d95f02", "#7570b3"]

    for i in range(len(x)):
        axes[0].errorbar(
            x[i], means[i], yerr=[[err_lo[i]], [err_hi[i]]],
            fmt="o", color=colors[i], ecolor=colors[i],
            elinewidth=2.2, capsize=6, markersize=7.5
        )
        axes[0].annotate(
            f"{means[i]:.3f}", xy=(x[i], means[i]),
            xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=8.8, fontweight="bold", color=colors[i]
        )
    axes[0].set_title("A. Group Means & 95% CIs (Log10 Cadmium)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=9.2)
    axes[0].set_ylabel("Mean Log10 Blood Cadmium [log10(ug/L)]", fontsize=9.5)
    axes[0].set_ylim(-0.80, 0.05)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)

    # پنل B: هیستوگرام پسماندها + منحنی نرمال
    mu_r, sd_r = float(np.mean(residuals)), float(np.std(residuals, ddof=1))
    x_grid = np.linspace(mu_r - 3.8 * sd_r, mu_r + 3.8 * sd_r, 300)
    axes[1].hist(residuals, bins=40, density=True, color="#3182bd", alpha=0.65, edgecolor="black", linewidth=0.4, label="ANOVA Residuals")
    axes[1].plot(x_grid, stats.norm.pdf(x_grid, mu_r, sd_r), color="darkred", linewidth=2.0, label=f"Normal(0, {sd_r:.2f}^2)")
    axes[1].set_title("B. ANOVA Residuals vs. Normal Curve", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Residual (Y_ij - Group Mean)", fontsize=9.5)
    axes[1].set_ylabel("Density", fontsize=9.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.3)

    # پنل C: نمودار Q-Q پسماندها
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    axes[2].scatter(osm, osr, s=9, alpha=0.40, color="#3182bd", label="Residual Quantiles")
    axes[2].plot(osm, slope * osm + intercept, color="darkred", linestyle="--", linewidth=1.8, label="Normal Line")
    axes[2].set_title("C. Normal Q-Q Plot of ANOVA Residuals", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Theoretical Normal Quantiles (z)", fontsize=9.5)
    axes[2].set_ylabel("Observed Residuals", fontsize=9.5)
    axes[2].grid(True, linestyle="--", alpha=0.45)
    axes[2].legend(fontsize=8.3)

    fig.suptitle("One-Way ANOVA Group Comparison and Residual Diagnostics (Log10 Blood Cadmium, N = 4,655)", fontsize=12.2, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "p3_fig3_anova_groups.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    return out_path
