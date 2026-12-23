import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.colors import qualitative
from sklearn.datasets import load_iris


SEED = 67
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]


#1 Подготовка данных
def get_samples():
    rng = np.random.default_rng(SEED)
    A = rng.normal(0, 1, 1000)
    B = rng.uniform(-3, 3, 1000)
    C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
    rng.shuffle(C)
    return {"A": A, "B": B, "C": C}


def get_iris():
    raw = load_iris(as_frame=True)
    df = raw.data.copy()
    df.columns = FEATURES
    df["species"] = raw.target_names[raw.target]
    return df


def prepare_data():
    print("Задание 1: подготовка данных")
    samples = get_samples()
    pd.DataFrame(samples).to_csv("lab3_samples.csv", index=False)
    print("Выборки сохранены в lab3_samples.csv, размеры:", {k: len(v) for k, v in samples.items()})
    df = get_iris()
    print("\nIris, первые пять строк:")
    print(df.head(5).to_string())
    print("Размер таблицы:", df.shape)
    print("Типы столбцов:")
    print(df.dtypes.to_string())
    print("Пропуски по столбцам:")
    print(df.isna().sum().to_string())
    print("Число наблюдений каждого вида:")
    print(df["species"].value_counts().to_string())


#2.1-2.2 Базовые характеристики
def describe(x):
    x = pd.Series(x)
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    return {"n": x.count(), "min": x.min(), "max": x.max(), "mean": x.mean(), "median": x.median(), "std": x.std(ddof=1),
            "Q0.25": q1, "Q0.75": q3, "R": x.max() - x.min(), "IQR": q3 - q1}


def make_summary():
    samples = get_samples()
    df = get_iris()
    rows = {}
    for name, x in samples.items():
        rows[name] = describe(x)
    for name in FEATURES:
        rows[name] = describe(df[name])
    table = pd.DataFrame(rows).T
    return table


def summary_tables():
    print("\nЗадание 2: базовые характеристики")
    table = make_summary()
    print(table.round(4).to_string())
    table.round(4).to_csv("lab3_summary.csv", encoding="utf-8-sig")

    #2.3 petal_length по видам
    df = get_iris()
    groups = df.groupby("species")["petal_length"].agg(["count", "mean", "median", "std"])
    print("\npetal_length по видам:")
    print(groups.round(4).to_string())
    groups.round(4).to_csv("lab3_petal_by_species.csv", encoding="utf-8-sig")

    #2.4 вариационный ряд A и выбор максимумов
    A = np.sort(get_samples()["A"])
    print("\nВариационный ряд A, первые пять:", np.round(A[:5], 4))
    print("Вариационный ряд A, последние пять:", np.round(A[-5:], 4))
    samples_part = table.loc[["A", "B", "C"]]
    print("Наибольшее стандартное отклонение среди A, B, C:", samples_part["std"].idxmax(), round(samples_part["std"].max(), 4))
    iris_part = table.loc[FEATURES]
    print("Наибольший IQR среди признаков Iris:", iris_part["IQR"].idxmax(), round(iris_part["IQR"].max(), 4))


#3.1 Гистограммы A, B, C
def plot_hist_abc():
    print("\nЗадание 3.1: гистограммы A, B, C")
    samples = get_samples()
    all_values = np.concatenate(list(samples.values()))
    edges = np.linspace(all_values.min(), all_values.max(), 21)
    centers = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]
    print("Границы интервалов: от", round(edges[0], 4), "до", round(edges[-1], 4), ", ширина", round(width, 4))


    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for i, (ax, (name, x)) in enumerate(zip(axes, samples.items())):
        ax.hist(x, bins=edges, color="C%d" % i, edgecolor="white")
        ax.axvline(x.mean(), color="red", linestyle="--", label="среднее = %.3f" % x.mean())
        ax.axvline(np.median(x), color="black", linestyle=":", label="медиана = %.3f" % np.median(x))
        ax.set_title("Выборка " + name)
        ax.set_ylabel("Число наблюдений")
        ax.legend()
        ax.grid(True)
    axes[-1].set_xlabel("Значение")
    fig.suptitle("Гистограммы выборок A, B, C (20 общих интервалов)")
    plt.tight_layout()
    plt.savefig("lab3_task3_1_hist_mpl.png", dpi=120)
    plt.close()


    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=["Выборка A", "Выборка B", "Выборка C"])
    for i, (name, x) in enumerate(samples.items()):
        counts, _ = np.histogram(x, bins=edges)
        fig.add_trace(go.Bar(x=centers, y=counts, width=width * 0.95, name="Выборка " + name, showlegend=False), row=i + 1, col=1)
    for i, (name, x) in enumerate(samples.items()):
        row = i + 1
        top = np.histogram(x, bins=edges)[0].max() * 1.1
        fig.add_trace(go.Scatter(x=[x.mean(), x.mean()], y=[0, top], mode="lines", line=dict(color="red", dash="dash"),
                                 name="среднее", legendgroup="mean", showlegend=(row == 1)), row=row, col=1)
        fig.add_trace(go.Scatter(x=[np.median(x), np.median(x)], y=[0, top], mode="lines", line=dict(color="black", dash="dot"),
                                 name="медиана", legendgroup="median", showlegend=(row == 1)), row=row, col=1)
        fig.update_yaxes(title_text="Число наблюдений", row=row, col=1)
    fig.update_xaxes(title_text="Значение", row=3, col=1)
    fig.update_layout(template="plotly_white", title="Гистограммы выборок A, B, C (20 общих интервалов)", height=800, width=800)
    fig.write_html("lab3_task3_1_hist_plotly.html", include_plotlyjs=True)


#3.2 Число интервалов для выборки C
def plot_hist_bins():
    print("\nЗадание 3.2: число интервалов для C")
    C = get_samples()["C"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, k in zip(axes, [5, 15, 40]):
        counts, edges, _ = ax.hist(C, bins=k, range=(C.min(), C.max()), color="C2", edgecolor="white")
        ax.set_title("Интервалов: %d" % k)
        ax.set_xlabel("Значение")
        ax.set_ylabel("Число наблюдений")
        ax.grid(True)
        print("k =", k, ", ширина интервала =", round(edges[1] - edges[0], 3), ", пустых интервалов =", int((counts == 0).sum()),
              ", наибольшее число наблюдений в интервале =", int(counts.max()))
        print("  числа наблюдений:", counts.astype(int).tolist())
    fig.suptitle("Выборка C: гистограммы при разном числе интервалов")
    plt.tight_layout()
    plt.savefig("lab3_task3_2_bins.png", dpi=120)
    plt.close()


#3.3 Столбчатая диаграмма видов
def plot_species_bar():
    print("\nЗадание 3.3: число растений каждого вида")
    df = get_iris()
    counts = df["species"].value_counts().reindex(SPECIES)
    shares = counts / counts.sum() * 100
    plt.figure(figsize=(6, 4))
    bars = plt.bar(counts.index, counts.values, color=["C0", "C1", "C2"])
    for bar, n, share in zip(bars, counts.values, shares.values):
        plt.text(bar.get_x() + bar.get_width() / 2, n + 0.8, "%d (%.1f%%)" % (n, share), ha="center")
    plt.ylim(0, 60)
    plt.xlabel("Вид ириса")
    plt.ylabel("Число растений")
    plt.title("Число растений каждого вида в наборе Iris")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig("lab3_task3_3_bar.png", dpi=120)
    plt.close()
    print(pd.DataFrame({"n": counts, "доля, %": shares.round(2)}).to_string())


#3.4 Ящик с усами
def box_stats(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    low_border = q1 - 1.5 * iqr
    high_border = q3 + 1.5 * iqr
    lower = x[x >= low_border].min()
    upper = x[x <= high_border].max()
    outliers = x[(x < low_border) | (x > high_border)]
    return {"q1": q1, "median": med, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper, "outliers": outliers}


def plot_boxplot():
    print("\nЗадание 3.4: ящик с усами petal_length")
    df = get_iris()
    data = [df.loc[df["species"] == s, "petal_length"].to_numpy() for s in SPECIES]
    stats = [box_stats(x) for x in data]
    for s, st in zip(SPECIES, stats):
        print(s, ": Q1 =", round(st["q1"], 3), ", медиана =", round(st["median"], 3), ", Q3 =", round(st["q3"], 3),
              ", IQR =", round(st["iqr"], 3), ", усы:", st["lower"], "-", st["upper"], ", выбросы:", st["outliers"].tolist())


    plt.figure(figsize=(6, 5))
    plt.boxplot(data, tick_labels=SPECIES, whis=1.5)
    for i, st in enumerate(stats):
        plt.text(i + 1.3, st["median"], "медиана = %.2f" % st["median"], va="center")
    plt.xlim(0.5, 4.0)
    plt.xlabel("Вид ириса")
    plt.ylabel("petal_length, см")
    plt.title("Длина лепестка по видам (усы: 1.5 IQR)")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig("lab3_task3_4_box_mpl.png", dpi=120)
    plt.close()


    fig = go.Figure()
    for s, st in zip(SPECIES, stats):
        fig.add_trace(go.Box(x=[s], q1=[st["q1"]], median=[st["median"]], q3=[st["q3"]], lowerfence=[st["lower"]],
                             upperfence=[st["upper"]], name=s, showlegend=False))
    for k, (s, st) in enumerate(zip(SPECIES, stats)):
        if len(st["outliers"]) > 0:
            fig.add_trace(go.Scatter(x=[s] * len(st["outliers"]), y=st["outliers"], mode="markers",
                                     marker=dict(color=qualitative.Plotly[k]), name=s + ": выбросы", showlegend=False))
    fig.update_layout(template="plotly_white", title="Длина лепестка по видам (усы: 1.5 IQR)", xaxis_title="Вид ириса",
                      yaxis_title="petal_length, см", width=600, height=500)
    fig.write_html("lab3_task3_4_box_plotly.html", include_plotlyjs=True)


#3.5 Диаграмма рассеяния
def plot_scatter():
    print("\nЗадание 3.5: petal_length и petal_width")
    df = get_iris()


    plt.figure(figsize=(7, 5))
    for s in SPECIES:
        part = df[df["species"] == s]
        plt.scatter(part["petal_length"], part["petal_width"], label=s, alpha=0.8)
    plt.xlabel("petal_length, см")
    plt.ylabel("petal_width, см")
    plt.title("Длина и ширина лепестка у трёх видов ириса")
    plt.legend(title="Вид")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("lab3_task3_5_scatter_mpl.png", dpi=120)
    plt.close()


    fig = go.Figure()
    for s in SPECIES:
        part = df[df["species"] == s]
        fig.add_trace(go.Scatter(x=part["petal_length"], y=part["petal_width"], mode="markers", name=s,
                                 marker=dict(opacity=0.8)))
    fig.update_layout(template="plotly_white", title="Длина и ширина лепестка у трёх видов ириса", xaxis_title="petal_length, см",
                      yaxis_title="petal_width, см", legend_title="Вид", width=700, height=500)
    fig.write_html("lab3_task3_5_scatter_plotly.html", include_plotlyjs=True)


#3.6 Корреляционная матрица
def plot_corr():
    print("\nЗадание 3.6: корреляционная матрица")
    df = get_iris()
    corr = df[FEATURES].corr(method="pearson")
    print(corr.round(2).to_string())
    corr.round(4).to_csv("lab3_corr.csv", encoding="utf-8-sig")
    fig = go.Figure(go.Heatmap(z=corr.values, x=FEATURES, y=FEATURES, zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=corr.values, texttemplate="%{text:.2f}", colorbar=dict(title="r")))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="plotly_white", title="Корреляции Пирсона между признаками Iris", width=600, height=550)
    fig.write_html("lab3_task3_6_corr_plotly.html", include_plotlyjs=True)

    #3.7 пара с наибольшим модулем корреляции
    best = None
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            r = corr.iloc[i, j]
            if best is None or abs(r) > abs(best[2]):
                best = (FEATURES[i], FEATURES[j], r)
    print("\nЗадание 3.7: пара с наибольшим |r|:", best[0], best[1], ", r =", round(best[2], 4))


#3.8 Эмпирическая функция распределения
def ecdf(x):
    xs = np.sort(x)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return np.concatenate([[xs[0]], xs]), np.concatenate([[0], ys])


def draw_ecdf(data, xlabel, title, filename, xline=None):
    plt.figure(figsize=(8, 5))
    for name, x in data.items():
        xs, ys = ecdf(x)
        line, = plt.step(xs, ys, where="post", label=name)
        med = np.median(x)
        plt.plot(med, 0.5, "o", color=line.get_color(), markeredgecolor="black")
        plt.vlines(med, 0, 0.5, color=line.get_color(), linestyle=":")
    plt.axhline(0.5, color="gray", linestyle="--", label="уровень 0.5")
    if xline is not None:
        plt.axvline(xline, color="red", linestyle="--", label="x = %g" % xline)
    plt.xlabel(xlabel)
    plt.ylabel("Накопленная доля наблюдений")
    plt.title(title)
    plt.ylim(0, 1.02)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close()


def plot_ecdf():
    print("\nЗадание 3.8: эмпирические функции распределения")
    samples = get_samples()
    df = get_iris()
    iris_data = {s: df.loc[df["species"] == s, "petal_length"].to_numpy() for s in SPECIES}

    #3.8(a) синтетические выборки
    draw_ecdf(samples, "Значение", "Эмпирические функции распределения выборок A, B, C", "lab3_task3_8a_ecdf_abc.png")

    #3.8(b) petal_length по видам, отметка x = 4 для пункта (c)
    draw_ecdf(iris_data, "petal_length, см", "Эмпирические функции распределения petal_length по видам", "lab3_task3_8b_ecdf_iris.png", xline=4)

    #3.8(c) доля растений с petal_length <= 4
    print("\nДоля растений с petal_length <= 4 см (подсчёт):")
    for s, x in iris_data.items():
        count = int((x <= 4).sum())
        print(s, ": ", count, "из", len(x), ", доля =", round(count / len(x), 4))

    #3.8(d) медианы и уровень 0.5
    print("\nМедианы и значение F(медиана):")
    for name, x in list(samples.items()) + list(iris_data.items()):
        xs = np.sort(x)
        n = len(xs)
        med = np.median(xs)
        print(name, ": n =", n, ", медиана =", round(med, 4), ", F(медиана) =", round((xs <= med).mean(), 4),
              ", x_(n/2) =", round(xs[n // 2 - 1], 4), ", x_(n/2+1) =", round(xs[n // 2], 4))


#5 Устойчивость среднего и медианы (бутстреп)
def bootstrap_stability(species="versicolor", count=1000):
    print("\nЗадание 5: бутстреп, вид", species)
    df = get_iris()
    x = df.loc[df["species"] == species, "petal_length"].to_numpy()
    n = len(x)
    print("n =", n, ", среднее исходной выборки =", round(x.mean(), 4), ", медиана исходной выборки =", round(np.median(x), 4))

    rng = np.random.default_rng(SEED)
    means = []
    medians = []
    for i in range(count):
        sample = rng.choice(x, size=n, replace=True)
        means.append(sample.mean())
        medians.append(np.median(sample))
    table = pd.DataFrame({"mean": means, "median": medians})
    table.index = table.index + 1
    table.index.name = "sample"
    table.to_csv("lab3_bootstrap.csv", encoding="utf-8-sig")
    result = pd.DataFrame({
        "среднее": table.mean(),
        "std": table.std(ddof=1),
        "min": table.min(),
        "max": table.max(),
        "размах": table.max() - table.min(),
        "2.5%": table.quantile(0.025),
        "97.5%": table.quantile(0.975),
        "разных значений": table.round(6).nunique(),
    })
    print(result.round(4).to_string())
    edges = np.linspace(table.min().min(), table.max().max(), 31)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    axes[0].hist(table["mean"], bins=edges, color="C0", edgecolor="white")
    axes[0].axvline(x.mean(), color="red", linestyle="--", label="среднее исходной выборки = %.3f" % x.mean())
    axes[0].set_title("Бутстреп-средние")
    axes[1].hist(table["median"], bins=edges, color="C1", edgecolor="white")
    axes[1].axvline(np.median(x), color="red", linestyle="--", label="медиана исходной выборки = %.3f" % np.median(x))
    axes[1].set_title("Бутстреп-медианы")
    for ax in axes:
        ax.set_xlabel("petal_length, см")
        ax.set_ylabel("Число бутстреп-выборок")
        ax.legend()
        ax.grid(True)
    fig.suptitle("Вид %s: распределение среднего и медианы по 1000 бутстреп-выборкам" % species)
    plt.tight_layout()
    plt.savefig("lab3_task5_bootstrap.png", dpi=120)
    plt.close()


#Запуски всех исследований
prepare_data()
summary_tables()
plot_hist_abc()
plot_hist_bins()
plot_species_bar()
plot_boxplot()
plot_scatter()
plot_corr()
plot_ecdf()
bootstrap_stability()