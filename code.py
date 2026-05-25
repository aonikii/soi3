
"""
Практическая работа №3: факторный анализ и экспертная оценка данных.


Что делает скрипт:
1) считывает ответы Google Forms из XLSX или CSV;
2) кодирует категориальные признаки;
3) рассчитывает полную матрицу экспертных оценок и интегральную матрицу;
4) считает описательную статистику;
5) строит графики;
6) проводит PCA по объектам;
7) проводит PCA по характеристикам экспертов;
8) считает критерий Фридмана и коэффициент конкордации Кендалла W;
9) находит «плохих» экспертов по IQR-правилу и пересчитывает согласованность;
10) строит множественную линейную регрессию;
11) сохраняет таблицы CSV/XLSX и графики PNG в папку результатов.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# -----------------------------
# 1. Пути к файлам
# -----------------------------
DATA_XLSX = Path("/mnt/data/сои3 (Ответы).xlsx")
DATA_CSV = Path("/mnt/data/сои3.csv")
OUT_DIR = Path("/mnt/data/soi3_results")
OUT_DIR.mkdir(exist_ok=True)

# -----------------------------
# 2. Вспомогательные функции
# -----------------------------
def save_fig(path: Path) -> None:
    """Сохранить текущий график."""
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# -----------------------------
# 3. Загрузка исходных данных
# -----------------------------
if DATA_XLSX.exists():
    raw = pd.read_excel(DATA_XLSX)
elif DATA_CSV.exists():
    raw = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
else:
    raise FileNotFoundError("Не найден файл с ответами: XLSX или CSV.")

N = len(raw)
print_header("Исходные данные")
print(f"Количество анкет: {N}")
print(f"Количество исходных столбцов: {raw.shape[1]}")

# Сопоставление колонок Google Forms по порядку анкеты
base_cols = {
    "timestamp": raw.columns[0],
    "group": raw.columns[1],
    "gender": raw.columns[2],
    "gpa_cat": raw.columns[3],
    "start": raw.columns[4],
    "daily": raw.columns[5],
    "discipline": raw.columns[6],
    "digital": raw.columns[7],
    "best": raw.columns[28],
    "most": raw.columns[29],
    "satisfaction": raw.columns[30],
    "confidence": raw.columns[31],
    "effect_belief": raw.columns[32],
}

methods = ["Конспекты", "Видеоуроки", "Нейросети", "Подготовка в группе", "Консультации"]
criteria = ["Эффективность", "Удобство", "Доступность", "Частота"]
cols_by_method = {method: raw.columns[8 + i * 4: 12 + i * 4].tolist() for i, method in enumerate(methods)}
K = len(methods)

# -----------------------------
# 4. Предобработка и кодирование
# -----------------------------
# Оценочные вопросы переводятся в числа
for cols in cols_by_method.values():
    for col in cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

for col_key in ["discipline", "digital", "satisfaction", "confidence"]:
    raw[base_cols[col_key]] = pd.to_numeric(raw[base_cols[col_key]], errors="coerce")

# Интегральная оценка способа = среднее по четырём критериям
for method, cols in cols_by_method.items():
    raw[f"{method}_инт"] = raw[cols].mean(axis=1)

object_cols = [f"{method}_инт" for method in methods]
object_matrix = raw[object_cols].copy()
object_matrix.columns = methods
raw["Интегральная оценка всех способов"] = object_matrix.mean(axis=1)

# Кодирование категориальных ответов
maps = {
    "В основном «отлично»": 5,
    "В основном «хорошо»": 4,
    "В основном «удовлетворительно»": 3,
    "Есть академические задолженности": 2,
    "Обычно не готовлюсь заранее": 0,
    "За 1 день": 1,
    "За 2–3 дня": 2,
    "За неделю": 3,
    "За 2 недели и более": 4,
    "Менее 1 часа": 1,
    "1–2 часа": 2,
    "3–4 часа": 3,
    "Более 4 часов": 4,
    "Совсем не влияет": 1,
    "Скорее не влияет": 2,
    "Затрудняюсь ответить": 3,
    "Скорее влияет": 4,
    "Да, сильно влияет": 5,
}

experts = pd.DataFrame({
    "Успеваемость": raw[base_cols["gpa_cat"]].map(maps),
    "Старт подготовки": raw[base_cols["start"]].map(maps),
    "Время подготовки в день": raw[base_cols["daily"]].map(maps),
    "Самодисциплина": raw[base_cols["discipline"]],
    "Цифровые навыки": raw[base_cols["digital"]],
    "Удовлетворенность подготовкой": raw[base_cols["satisfaction"]],
    "Уверенность перед экзаменом": raw[base_cols["confidence"]],
    "Вера во влияние способа": raw[base_cols["effect_belief"]].map(maps),
})

missing_in_experts = experts.isna().sum()
if missing_in_experts.sum() > 0:
    print_header("Предупреждение: пропуски после кодирования")
    print(missing_in_experts[missing_in_experts > 0])

# -----------------------------
# 5. Полные рабочие матрицы
# -----------------------------
raw_rating_matrix = pd.DataFrame({"Анкета": np.arange(1, N + 1)})
for method, cols in cols_by_method.items():
    for crit, col in zip(criteria, cols):
        raw_rating_matrix[f"{method}: {crit}"] = raw[col]

integral_matrix = object_matrix.copy()
integral_matrix.insert(0, "Анкета", np.arange(1, N + 1))

# -----------------------------
# 6. Описательная статистика
# -----------------------------
desc_objects = object_matrix.describe().T[["mean", "50%", "std", "min", "max"]].reset_index()
desc_objects.columns = ["Объект", "Среднее", "Медиана", "Ст. откл.", "Мин", "Макс"]
desc_objects["Ранг"] = desc_objects["Среднее"].rank(ascending=False, method="min").astype(int)
desc_objects = desc_objects[["Объект", "Ранг", "Среднее", "Медиана", "Ст. откл.", "Мин", "Макс"]].sort_values("Ранг")

criteria_rows = []
for method, cols in cols_by_method.items():
    for crit, col in zip(criteria, cols):
        criteria_rows.append({
            "Способ": method,
            "Критерий": crit,
            "Среднее": raw[col].mean(),
            "Медиана": raw[col].median(),
            "Ст. откл.": raw[col].std(),
            "Мин": raw[col].min(),
            "Макс": raw[col].max(),
        })
criteria_stats = pd.DataFrame(criteria_rows)

# Распределения категориальных ответов
group_counts = raw[base_cols["group"]].astype(str).value_counts().sort_index()
gender_counts = raw[base_cols["gender"]].astype(str).value_counts()
gpa_counts = raw[base_cols["gpa_cat"]].astype(str).value_counts()
best_counts = raw[base_cols["best"]].astype(str).value_counts()
most_counts = raw[base_cols["most"]].astype(str).value_counts()
start_counts = raw[base_cols["start"]].astype(str).value_counts()
daily_counts = raw[base_cols["daily"]].astype(str).value_counts()

print_header("Описательная статистика интегральных оценок")
print(desc_objects.round(3).to_string(index=False))

# -----------------------------
# 7. Графики описательной статистики
# -----------------------------
plots = {}

plt.figure(figsize=(7, 4))
ax = group_counts.plot(kind="bar")
plt.title("Распределение респондентов по учебным группам")
plt.xlabel("Группа")
plt.ylabel("Количество респондентов")
plt.xticks(rotation=0)
for patch in ax.patches:
    ax.annotate(str(int(patch.get_height())),
                (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                ha="center", va="bottom")
plots["groups"] = OUT_DIR / "fig1_groups.png"
save_fig(plots["groups"])

plt.figure(figsize=(7, 4))
mean_obj = object_matrix.mean().sort_values(ascending=True)
ax = mean_obj.plot(kind="barh")
plt.title("Средние интегральные оценки способов подготовки")
plt.xlabel("Средняя оценка, 1–5")
plt.ylabel("Способ подготовки")
plt.xlim(0, 5)
for patch in ax.patches:
    ax.annotate(f"{patch.get_width():.2f}",
                (patch.get_width() + 0.03, patch.get_y() + patch.get_height() / 2),
                va="center")
plots["mean_objects"] = OUT_DIR / "fig2_mean_objects.png"
save_fig(plots["mean_objects"])

plt.figure(figsize=(7, 4))
best_most = pd.DataFrame({
    "Самый эффективный": best_counts,
    "Используется чаще всего": most_counts,
}).fillna(0).astype(int)
best_most = best_most.reindex(methods).fillna(0)
best_most.plot(kind="bar")
plt.title("Выбор наиболее эффективного и наиболее используемого способа")
plt.xlabel("Способ подготовки")
plt.ylabel("Количество ответов")
plt.xticks(rotation=25, ha="right")
plt.legend(loc="upper right")
plots["best_most"] = OUT_DIR / "fig3_best_most.png"
save_fig(plots["best_most"])

# -----------------------------
# 8. Факторный анализ объектов: PCA и корреляции Спирмена
# -----------------------------
scaler_obj = StandardScaler()
X_obj = scaler_obj.fit_transform(object_matrix)
pca_obj = PCA().fit(X_obj)
obj_explained = pca_obj.explained_variance_ratio_
obj_loadings = pd.DataFrame(
    pca_obj.components_.T,
    index=methods,
    columns=[f"PC{i + 1}" for i in range(K)],
).reset_index().rename(columns={"index": "Объект"})

plt.figure(figsize=(7, 4))
plt.bar(range(1, K + 1), obj_explained * 100)
plt.title("Доля объяснённой дисперсии факторов PCA по объектам")
plt.xlabel("Номер компоненты")
plt.ylabel("Объяснённая дисперсия, %")
plt.xticks(range(1, K + 1))
plots["pca_objects"] = OUT_DIR / "fig4_pca_objects.png"
save_fig(plots["pca_objects"])

corr_objects = object_matrix.corr(method="spearman")
plt.figure(figsize=(6, 5))
im = plt.imshow(corr_objects, vmin=-1, vmax=1)
plt.xticks(range(K), methods, rotation=35, ha="right")
plt.yticks(range(K), methods)
plt.title("Корреляции Спирмена между интегральными оценками способов")
plt.colorbar(im, fraction=0.046, pad=0.04)
for i in range(K):
    for j in range(K):
        plt.text(j, i, f"{corr_objects.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
plots["corr_objects"] = OUT_DIR / "fig5_corr_objects.png"
save_fig(plots["corr_objects"])

print_header("PCA по объектам: объяснённая дисперсия")
print(pd.DataFrame({
    "Компонента": [f"PC{i + 1}" for i in range(K)],
    "Доля дисперсии": obj_explained,
    "Доля дисперсии, %": obj_explained * 100,
}).round(3).to_string(index=False))

print_header("PCA по объектам: нагрузки компонент")
print(obj_loadings.round(3).to_string(index=False))

# -----------------------------
# 9. Оценка согласованности экспертов
# -----------------------------
mat = object_matrix.to_numpy(dtype=float)
friedman = stats.friedmanchisquare(*[mat[:, j] for j in range(K)])
chi2 = float(friedman.statistic)
friedman_p = float(friedman.pvalue)
W = chi2 / (N * (K - 1))

ranks = np.vstack([stats.rankdata(row, method="average") for row in mat])
rank_sums = ranks.sum(axis=0)
rank_table = pd.DataFrame({
    "Объект": methods,
    "Сумма рангов": rank_sums,
    "Средний ранг": rank_sums / N,
}).sort_values("Сумма рангов", ascending=False)

# Поиск «плохих» экспертов: корреляция индивидуального ранга с групповым ранжированием
mean_scores = mat.mean(axis=0)
group_rank = stats.rankdata(mean_scores, method="average")
individual_rho = []
for row in ranks:
    rho = stats.spearmanr(row, group_rank).statistic
    individual_rho.append(float(rho))
individual_rho = np.array(individual_rho)

q1, q3 = np.nanpercentile(individual_rho, [25, 75])
iqr = q3 - q1
threshold = q1 - 1.5 * iqr
bad_idx = np.where(individual_rho < threshold)[0]

mask_good = np.ones(N, dtype=bool)
mask_good[bad_idx] = False
mat_good = mat[mask_good]

if len(bad_idx) > 0:
    friedman_good = stats.friedmanchisquare(*[mat_good[:, j] for j in range(K)])
    chi2_good = float(friedman_good.statistic)
    p_good = float(friedman_good.pvalue)
    W_good = chi2_good / (mat_good.shape[0] * (K - 1))
else:
    chi2_good = chi2
    p_good = friedman_p
    W_good = W

agreement_summary = pd.DataFrame([
    {
        "Вариант": "Исходная группа",
        "N экспертов": N,
        "χ² Фридмана": chi2,
        "p-value": friedman_p,
        "W Кендалла": W,
    },
    {
        "Вариант": "После исключения плохих экспертов",
        "N экспертов": int(mask_good.sum()),
        "χ² Фридмана": chi2_good,
        "p-value": p_good,
        "W Кендалла": W_good,
    },
])

bad_experts_table = pd.DataFrame({
    "Анкета": np.arange(1, N + 1),
    "rho с групповым ранжированием": individual_rho,
    "Плохой эксперт по IQR": np.arange(N)[:, None].flatten() + 1,
})
bad_experts_table["Плохой эксперт по IQR"] = bad_experts_table["Анкета"].isin(bad_idx + 1)

plt.figure(figsize=(7, 4))
plt.hist(individual_rho, bins=8, edgecolor="black")
plt.axvline(threshold, linestyle="--", label=f"Граница IQR: {threshold:.2f}")
plt.title("Согласованность отдельных экспертов с групповым ранжированием")
plt.xlabel("Корреляция Спирмена с групповым ранжированием")
plt.ylabel("Количество экспертов")
plt.legend()
plots["bad_experts"] = OUT_DIR / "fig6_bad_experts.png"
save_fig(plots["bad_experts"])

print_header("Согласованность экспертов")
print(agreement_summary.round(6).to_string(index=False))
print("\nСуммы рангов:")
print(rank_table.round(3).to_string(index=False))
print(f"\nНомера плохих экспертов по IQR: {(bad_idx + 1).tolist()}")

# -----------------------------
# 10. Факторный анализ характеристик экспертов
# -----------------------------
scaler_exp = StandardScaler()
X_exp = scaler_exp.fit_transform(experts)
pca_exp = PCA().fit(X_exp)
exp_explained = pca_exp.explained_variance_ratio_
exp_loadings = pd.DataFrame(
    pca_exp.components_.T,
    index=experts.columns,
    columns=[f"F{i + 1}" for i in range(experts.shape[1])],
).reset_index().rename(columns={"index": "Характеристика"})

plt.figure(figsize=(7, 4))
plt.bar(range(1, len(exp_explained) + 1), exp_explained * 100)
plt.title("Доля объяснённой дисперсии факторов PCA характеристик экспертов")
plt.xlabel("Номер компоненты")
plt.ylabel("Объяснённая дисперсия, %")
plt.xticks(range(1, len(exp_explained) + 1))
plots["pca_experts"] = OUT_DIR / "fig7_pca_experts.png"
save_fig(plots["pca_experts"])

# Корреляции характеристик экспертов с общей оценкой способов
corr_rows = []
for col in experts.columns:
    rho, p_value = stats.spearmanr(experts[col], raw["Интегральная оценка всех способов"], nan_policy="omit")
    corr_rows.append({"Характеристика": col, "rho Спирмена": rho, "p-value": p_value})
expert_corr = pd.DataFrame(corr_rows).sort_values("p-value")

plt.figure(figsize=(8, 4.5))
bar_data = expert_corr.set_index("Характеристика")["rho Спирмена"].sort_values()
bar_data.plot(kind="barh")
plt.title("Связь характеристик экспертов с общей оценкой способов")
plt.xlabel("rho Спирмена")
plt.ylabel("Характеристика эксперта")
plots["expert_corr"] = OUT_DIR / "fig8_expert_corr.png"
save_fig(plots["expert_corr"])

print_header("PCA характеристик экспертов: объяснённая дисперсия")
print(pd.DataFrame({
    "Компонента": [f"F{i + 1}" for i in range(len(exp_explained))],
    "Доля дисперсии": exp_explained,
    "Доля дисперсии, %": exp_explained * 100,
}).round(3).to_string(index=False))

print_header("PCA характеристик экспертов: нагрузки компонент")
print(exp_loadings.round(3).to_string(index=False))

print_header("Корреляции характеристик экспертов с общей интегральной оценкой")
print(expert_corr.round(3).to_string(index=False))

# -----------------------------
# 11. Регрессионный анализ
# -----------------------------
y = experts["Уверенность перед экзаменом"]
X = experts[[
    "Успеваемость",
    "Старт подготовки",
    "Время подготовки в день",
    "Самодисциплина",
    "Цифровые навыки",
    "Вера во влияние способа",
]]
X_const = sm.add_constant(X)
reg_model = sm.OLS(y, X_const, missing="drop").fit()

reg_params = pd.DataFrame({
    "Переменная": reg_model.params.index,
    "Коэффициент": reg_model.params.values,
    "Std. Error": reg_model.bse.values,
    "t-stat": reg_model.tvalues.values,
    "p-value": reg_model.pvalues.values,
})

reg_summary = pd.DataFrame([{
    "R²": reg_model.rsquared,
    "Скорректированный R²": reg_model.rsquared_adj,
    "F-statistic": reg_model.fvalue,
    "F p-value": reg_model.f_pvalue,
}])

pred = reg_model.predict(X_const)
plt.figure(figsize=(6, 4))
plt.scatter(y, pred)
lims = [min(y.min(), pred.min()) - 0.2, max(y.max(), pred.max()) + 0.2]
plt.plot(lims, lims, linestyle="--")
plt.xlim(lims)
plt.ylim(lims)
plt.title("Регрессия: фактическая и прогнозная уверенность")
plt.xlabel("Фактическая уверенность")
plt.ylabel("Прогнозная уверенность")
plots["regression"] = OUT_DIR / "fig9_regression.png"
save_fig(plots["regression"])

print_header("Регрессионный анализ")
print(reg_params.round(3).to_string(index=False))
print("\nПоказатели модели:")
print(reg_summary.round(3).to_string(index=False))

# -----------------------------
# 12. Экспорт расчётных таблиц
# -----------------------------
raw_rating_matrix.to_csv(OUT_DIR / "01_full_rating_matrix.csv", index=False, encoding="utf-8-sig")
integral_matrix.to_csv(OUT_DIR / "02_integral_matrix.csv", index=False, encoding="utf-8-sig")
desc_objects.to_csv(OUT_DIR / "03_descriptive_statistics_objects.csv", index=False, encoding="utf-8-sig")
criteria_stats.to_csv(OUT_DIR / "04_criteria_statistics.csv", index=False, encoding="utf-8-sig")
obj_loadings.to_csv(OUT_DIR / "05_pca_object_loadings.csv", index=False, encoding="utf-8-sig")
rank_table.to_csv(OUT_DIR / "06_rank_sums.csv", index=False, encoding="utf-8-sig")
agreement_summary.to_csv(OUT_DIR / "07_agreement_summary.csv", index=False, encoding="utf-8-sig")
bad_experts_table.to_csv(OUT_DIR / "08_bad_experts.csv", index=False, encoding="utf-8-sig")
exp_loadings.to_csv(OUT_DIR / "09_pca_expert_loadings.csv", index=False, encoding="utf-8-sig")
expert_corr.to_csv(OUT_DIR / "10_expert_correlations.csv", index=False, encoding="utf-8-sig")
reg_params.to_csv(OUT_DIR / "11_regression_coefficients.csv", index=False, encoding="utf-8-sig")
reg_summary.to_csv(OUT_DIR / "12_regression_summary.csv", index=False, encoding="utf-8-sig")

# Все ключевые таблицы в одном Excel-файле
with pd.ExcelWriter(OUT_DIR / "all_calculation_tables.xlsx", engine="openpyxl") as writer:
    raw_rating_matrix.to_excel(writer, sheet_name="full_rating_matrix", index=False)
    integral_matrix.to_excel(writer, sheet_name="integral_matrix", index=False)
    desc_objects.to_excel(writer, sheet_name="object_statistics", index=False)
    criteria_stats.to_excel(writer, sheet_name="criteria_statistics", index=False)
    obj_loadings.to_excel(writer, sheet_name="pca_objects", index=False)
    corr_objects.to_excel(writer, sheet_name="object_correlations")
    rank_table.to_excel(writer, sheet_name="rank_sums", index=False)
    agreement_summary.to_excel(writer, sheet_name="agreement", index=False)
    bad_experts_table.to_excel(writer, sheet_name="bad_experts", index=False)
    exp_loadings.to_excel(writer, sheet_name="pca_experts", index=False)
    expert_corr.to_excel(writer, sheet_name="expert_correlations", index=False)
    reg_params.to_excel(writer, sheet_name="regression", index=False)
    reg_summary.to_excel(writer, sheet_name="regression_summary", index=False)

print_header("Готово")
print(f"Папка с результатами: {OUT_DIR}")
print("Созданы только таблицы расчётов и PNG-графики. DOCX-отчёт этим скриптом не создаётся.")
