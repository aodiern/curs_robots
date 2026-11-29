"""Кривые обучения запуска `ssrl_colab` (MuJoCo MJX) по таблице оценок журнала.

Данные — все строки первого фрагмента журнала (таблица В.1 курсовой, шаги 0–34000).
Вечерний блок 37000–40000 — повторный старт и на эту кривую не наносится.
Пишет ../../coursework/figures/ssrl_colab_eval.csv и .png относительно репозитория.

Usage:
  python plot_colab_eval.py [out_prefix]
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = [0, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
         11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000,
         20000, 21000, 22000, 23000, 24000, 25000, 26000, 27000, 28000,
         29000, 30000, 31000, 32000, 33000, 34000]
REWARD = [267.42197, 339.70743, 8.091952, 3.464085, 61.67297, -7.3072224,
          -227.8396, -75.2561, -13.087999, -24.613867, -83.03242,
          -13.304273, -36.685852, -32.502636, -64.5731, -213.94489,
          -26.041828, -34.786858, -45.232033, -28.182674, -77.084305,
          -78.53508, -20.29608, -43.25483, -35.37156, -15.012997,
          -76.84693, -72.37756, -99.795845, -47.17653, -29.673367,
          -68.00825, -63.32706, -19.791248]
EP_LEN = [1000, 1000, 80, 167, 392, 47, 302, 223, 107, 83, 307, 93, 99,
          96, 73, 366, 61, 73, 136, 88, 259, 293, 81, 121, 64, 61, 114,
          112, 175, 113, 55, 182, 134, 53]
AVG_VEL = [-0.086977, -0.010774, 0.127151, 0.057693, 0.191886, 0.104964,
           0.047453, 0.336005, 0.099860, -0.239362, -0.018660, 0.276721,
           -0.055331, 0.023311, 0.020310, -0.101496, 0.134147, -0.060721,
           0.179758, 0.199802, 0.075169, 0.036665, 0.143300, 0.129249,
           -0.179455, 0.378892, -0.065928, 0.313962, 0.592073, 0.530025,
           0.025479, 0.278684, 0.174540, 0.608597]
MODEL_ERR = [None, 0.11123954, 0.11571843, 0.08851767, 0.359304, 0.46320167,
             0.53323865, 0.67920667, 0.873785, 0.9951307, 1.0855772,
             1.0668141, 1.1090009, 1.1803421, 1.2098742, 1.2648699, 1.3781818,
             1.4282094, 1.5775974, 1.6235995, 1.6764991, 1.742741, 1.7971412,
             1.7438451, 1.7353289, 1.8172383, 1.9304916, 1.9845383, 2.1151197,
             2.2223864, 2.3793824, 2.4566374, 2.553041, 2.7185712]


def main():
    n = len(STEPS)
    if not (n == len(REWARD) == len(EP_LEN) == len(AVG_VEL) == len(MODEL_ERR)):
        raise SystemExit("длины рядов рисунка 4.1 не совпали")

    out = sys.argv[1] if len(sys.argv) > 1 else "../figures/ssrl_colab_eval"

    with open(out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["steps", "reward", "episode_length", "avg_forward_vel_mps",
                    "model_test_loss"])
        for i, s in enumerate(STEPS):
            w.writerow([s, REWARD[i], EP_LEN[i], AVG_VEL[i],
                        "" if MODEL_ERR[i] is None else MODEL_ERR[i]])

    fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)

    ax[0].axvspan(2000, STEPS[-1], color="0.92", zorder=0)
    ax[0].plot(STEPS, REWARD, "o-", color="tab:blue", markersize=3.5)
    ax[0].axhline(0, color="k", linewidth=0.6)
    ax[0].set_ylabel("Награда за эпизод")
    ax[0].annotate("первое обновление политики", xy=(2000, 339.7),
                   xytext=(6000, 280), fontsize=8,
                   arrowprops=dict(arrowstyle="->", lw=0.8))
    ax[0].grid(True, alpha=0.3)

    ax[1].axvspan(2000, STEPS[-1], color="0.92", zorder=0)
    ax[1].plot(STEPS, EP_LEN, "s-", color="tab:green", markersize=3.5)
    ax[1].axhline(1000, color="k", linestyle="--", linewidth=0.8)
    ax[1].set_ylabel("Средняя длина эпизода")
    ax[1].grid(True, alpha=0.3)

    steps_err = [s for s, e in zip(STEPS, MODEL_ERR) if e is not None]
    errs = [e for e in MODEL_ERR if e is not None]
    ax[2].plot(steps_err, errs, "^--", color="tab:red", markersize=3.5)
    ax[2].set_ylabel("Тестовая ошибка модели")
    ax[2].set_xlabel("Шаги реальной среды до оценки")
    ax[2].grid(True, alpha=0.3)

    ax[0].set_title("Запуск `ssrl_colab` (backend=mjx, GPU): все оценки "
                    "первого фрагмента до 34000 шагов")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200)
    print(f"wrote {out}.csv and {out}.png ({n} evals)")


if __name__ == "__main__":
    main()
