"""Phần code dùng chung cho các notebook trong notebooks/kaggle (Kaggle hoặc Colab).

Notebook chỉ đặt tham số rồi gọi:

    s = Session("paper", mode="formal", datasets=[...], ...)
    s.train()          # chạy scripts.best_epoch (= scripts.formal + chấm thêm epoch tốt nhất)
    s.show_final()     # kết quả cuối
    s.show_paper()     # so sánh với bài báo (điểm chính thức và epoch tốt nhất)
    s.show_analysis()  # phân tích sơ bộ
    s.sync_tables()    # đưa các bảng tổng hợp lên W&B

Không có gì trong file này ảnh hưởng tới huấn luyện: điểm chính thức vẫn do scripts.formal tính.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from importlib.util import find_spec
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from scripts.formal import FROZEN, STUDIES, runner
from src.data.download import PROJECT

NAN = float("nan")
METRICS = {"acc": "ACC", "nmi": "NMI", "ari": "ARI", "macro_f1": "F1"}
INTERNAL = {
    "silhouette": "Silhouette (cao hơn tốt hơn)",
    "davies_bouldin": "Davies–Bouldin (thấp hơn tốt hơn)",
    "calinski_harabasz": "Calinski–Harabasz (cao hơn tốt hơn)",
}
ABLATION = ["Baseline-P", "Baseline-D", "Baseline-F", "Baseline-S"]

# order: thứ tự hiển thị; refs: {mô hình: (số bảng trong configs/paper_scores.csv, tên trong bảng)};
# extra: giá trị chỉ có trong phần văn bản của bài; names: tên tương ứng trong bài báo.
STUDY = {
    "paper": dict(
        order=["DFCN", "Baseline-P", "Baseline-D", "DCRN-A"],
        refs={m: (4, m) for m in ("DFCN", "Baseline-P", "Baseline-D", "DCRN-A")},
        extra={},
        names={"DFCN": "Baseline", "DCRN-A": "Baseline-P-D"},
        figure="Bảng 4",
    ),
    "dual": dict(
        order=["DFCN", "Baseline-F", "Baseline-S", "Baseline-D"],
        refs={"DFCN": (4, "DFCN"), "Baseline-D": (4, "Baseline-D")},
        # Văn bản: Baseline-S "obtains 3.60% accuracy improvement on DBLP" so với Baseline (76.00).
        extra={("dblp", "Baseline-S", "acc"): (76.00 + 3.60, NAN)},
        names={"DFCN": "Baseline", "Baseline-D": "Baseline-F-S"},
        figure="Hình 5",
    ),
    "custom": dict(
        order=["DCRN-A", "Random-10"],
        refs={"DCRN-A": (4, "DCRN-A")},
        extra={},
        names={"DCRN-A": "độ tương đồng", "Random-10": "ngẫu nhiên"},
        figure="ablation tự thiết kế",
    ),
    "wiki": dict(order=["K-Means", "DFCN", "DCRN-A"], refs={}, extra={}, names={}, figure="Wiki"),
}


def fmt(mean, std=NAN):
    if pd.isna(mean):
        return "—"
    return f"{mean:.2f}" if pd.isna(std) else f"{mean:.2f} ± {std:.2f}"


def spread(values):
    return values.std(ddof=0) if len(values) > 1 else NAN


class Session:
    def __init__(self, study, *, mode="smoke", datasets=None, first_seed=0, last_seed=9, best_every=10, best_every_large=50,
                 wandb_api_key="", wandb_entity="", wandb_project="", sync_wandb=True,
                 sync_summary_tables=True, run_attributes=False, resume_from="", save_to_drive=True):
        if runner.source_digest() != FROZEN:
            raise ValueError("src/ không khớp mã băm frozen của pipeline.")
        if mode not in ("smoke", "review", "formal"):
            raise ValueError("mode phải là smoke, review hoặc formal.")
        allowed, self.models = STUDIES[study]
        datasets = list(datasets or allowed)
        if len(set(datasets)) != len(datasets) or not set(datasets) <= set(allowed):
            raise ValueError(f"Chọn các tập dữ liệu khác nhau trong {list(allowed)}")
        if not 0 <= first_seed <= last_seed <= 9:
            raise ValueError("Chọn khoảng seed trong 0–9 với first_seed <= last_seed.")
        self.study, self.mode, self.datasets = study, mode, datasets
        self.seeds = [first_seed] if mode == "smoke" else list(range(first_seed, last_seed + 1))
        self.best_every, self.best_every_large, self.run_attributes = best_every, best_every_large, run_attributes
        self.cfg = STUDY[study]
        self.kaggle = Path("/kaggle/working").exists()
        self.colab = "google.colab" in sys.modules
        self.env = os.environ.copy()
        for name, value in (("WANDB_ENTITY", wandb_entity), ("WANDB_PROJECT", wandb_project)):
            if value.strip():
                self.env[name] = value.strip()
        self.upload = mode == "formal" and sync_wandb
        self.sync_summary_tables = sync_summary_tables
        if self.upload:
            key = self._wandb_key(wandb_api_key)
            if not key:
                raise RuntimeError(
                    "Chưa có W&B key: điền WANDB_API_KEY ở ô thiết lập, hoặc thêm Secret WANDB_API_KEY "
                    "(Kaggle: Add-ons → Secrets; Colab: Secrets). Đặt sync_wandb = False để chỉ lưu offline.")
            self.env["WANDB_API_KEY"] = key
        self.paper = pd.read_csv(PROJECT / "configs/paper_scores.csv")
        self.loaded = False
        if mode == "review":
            self.out = PROJECT / "results/formal"
            print(f"{study}: chế độ review, đọc bảng lưu sẵn trong repo.")
            return
        self._prepare(resume_from, save_to_drive)

    # ------------------------------------------------------------------ chuẩn bị
    def _wandb_key(self, given):
        key = (given or os.environ.get("WANDB_API_KEY", "")).strip()
        if not key and self.kaggle:
            try:
                from kaggle_secrets import UserSecretsClient
                key = (UserSecretsClient().get_secret("WANDB_API_KEY") or "").strip()
            except Exception:
                pass
        if not key and self.colab:
            try:
                from google.colab import userdata
                key = (userdata.get("WANDB_API_KEY") or "").strip()
            except Exception:
                pass
        return key

    def _prepare(self, resume_from, save_to_drive):
        import torch
        from src.data import DATASETS

        if sys.version_info < (3, 11):
            raise RuntimeError("Pipeline cần Python 3.11 trở lên.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tag = FROZEN[:12]
        if self.kaggle:
            self.out = Path("/kaggle/working/dcrn") / tag / f"{self.device}-{torch.__version__}"
        elif self.colab:
            base = Path("/content/dcrn")
            if save_to_drive:
                from google.colab import drive
                drive.mount("/content/drive")
                base = Path("/content/drive/MyDrive/DCRN")
            self.out = base / tag / self.device
        else:
            self.out = PROJECT / "runs" / tag / f"{self.device}-{torch.__version__}"
        if resume_from:
            self._resume(Path(resume_from))
        self.out.mkdir(parents=True, exist_ok=True)
        self.env["WANDB_DIR"] = str(self.out)
        if self.mode == "formal" and find_spec("wandb") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wandb"], check=True)
        have_raw = all((PROJECT / "data/raw" / DATASETS[name].filename).exists() for name in self.datasets)
        self.run("-m", "src.data", *self.datasets, *(["--offline"] if have_raw else []))
        gpu = (f"{torch.cuda.get_device_name()}, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB trống"
               if self.device == "cuda" else "CPU (nên dùng GPU cho formal)")
        print(f"{self.study}: {gpu}; torch {torch.__version__}; output {self.out}")

    def _resume(self, previous):
        if previous.name != self.out.name or not (previous / "runs").is_dir():
            raise ValueError(f"resume_from phải là thư mục {self.out.name} của phiên trước, có chứa runs/.")
        if self.out.exists():
            print("Đã có output ở máy này, không chép lại từ resume_from.")
            return
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.out.parent) as stage:
            copy = Path(stage) / "restore"
            for item in previous.rglob("*"):  # input của Kaggle chỉ đọc, nên chép từng file
                if item.is_file() and not item.is_symlink():
                    target = copy / item.relative_to(previous)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(item, target)
            copy.rename(self.out)

    def run(self, *args, **extra_env):
        """Chạy một lệnh Python; log đầy đủ vào out/logs/<study>.log, chỉ in các dòng RESULT."""
        child = dict(self.env, WANDB_MODE="online" if "--wandb-online" in args else "offline", **extra_env)
        log = self.out / "logs" / f"{self.study}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        tail = deque(maxlen=30)
        with log.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen([sys.executable, "-u", *map(str, args)], cwd=PROJECT, env=child, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       encoding="utf-8", errors="replace")
            for text in process.stdout:
                stream.write(text)
                tail.append(text)
                if text.startswith("RESULT "):
                    print(text[7:].rstrip(), flush=True)
            process.wait()
        if process.returncode:
            print("".join(tail))
            raise RuntimeError(f"Lệnh lỗi, log đầy đủ ở {log}")

    # ------------------------------------------------------------------ huấn luyện
    def train(self):
        if self.mode == "review":
            print("Chế độ review: không huấn luyện.")
            return
        options = ["--smoke", "--no-wandb"] if self.mode == "smoke" else ["--wandb-online"] if self.upload else []
        print(f"Chạy {self.study}: {', '.join(self.datasets)}; seed {self.seeds[0]}–{self.seeds[-1]}; "
              f"mô hình {', '.join(self.models)}. Mô hình nào đã có kết quả thì bỏ qua.")
        self.run("-m", "scripts.best_epoch", "--study", self.study, "--datasets", *self.datasets,
                 "--seeds", *self.seeds, "--device", self.device, "--output", self.out, *options,
                 BEST_EVERY=str(self.best_every), BEST_EVERY_LARGE=str(self.best_every_large))
        if self.mode == "formal" and self.run_attributes:
            self.run("-m", "scripts.attribute_control", "--datasets", *self.datasets, "--output", self.out)
            self.run("-m", "scripts.formal", "--summarize", "--output", self.out)
        saved = self.out / "runs/smoke/endpoints.csv" if self.mode == "smoke" else self.out / f"{self.study}.csv"
        print(f"Đã lưu kết quả ở {saved}. Log đầy đủ: {self.out / 'logs' / (self.study + '.log')}")
        self.loaded = False

    # ------------------------------------------------------------------ đọc kết quả
    @property
    def runs_root(self):
        return self.out / "runs/smoke" if self.mode == "smoke" else self.out

    def load(self):
        if self.loaded:
            return
        self.loaded = True
        self.best = self._load_best()
        if self.mode == "smoke":
            self.table = self.pairs = self.endpoints = None
            self.shown = []
            return
        self.table = pd.read_csv(self.out / f"{self.study}.csv")
        self.pairs = pd.read_csv(self.out / "pairs.csv")
        path = self.out / "endpoints.csv"
        self.endpoints = pd.read_csv(path) if path.exists() else None
        self.shown = [ds for ds in self.datasets if ((self.table.dataset == ds) & (self.table.n > 0)).any()]
        missing = [ds for ds in self.datasets if ds not in self.shown]
        if missing:
            print("Chưa có kết quả cho:", ", ".join(missing))

    def _load_best(self):
        rows = []
        for ds in self.datasets:
            for seed in range(10):
                folder = self.runs_root / "runs" / ds / str(seed) / f"seed-{seed}"
                for model in self.cfg["order"]:
                    path = folder / f"{model}.best.json"
                    if path.exists():
                        r = json.loads(path.read_text())
                        rows.append(dict(dataset=ds, model=model, seed=seed, best_epoch=r["best"]["epoch"],
                                         **{m: r["best"][m] for m in METRICS},
                                         **{"final_" + m: r["final"][m] for m in METRICS},
                                         **r.get("internal", {}), history=r["history"]))
        columns = ["dataset", "model", "seed", "best_epoch", *METRICS, *("final_" + m for m in METRICS),
                   *INTERNAL, "history"]
        return pd.DataFrame(rows, columns=columns)

    def _present(self, models):
        return [m for m in self.cfg["order"] if m in set(models)]

    def _label(self, model):
        name = self.cfg["names"].get(model)
        return f"{model} ({name})" if name else model

    def paper_ref(self, ds, model, metric):
        if (ds, model, metric) in self.cfg["extra"]:
            return self.cfg["extra"][ds, model, metric]
        if model not in self.cfg["refs"]:
            return NAN, NAN
        number, name = self.cfg["refs"][model]
        p = self.paper
        row = p[(p.table == number) & (p.dataset == ds) & (p.model == name) & (p.metric == metric)]
        return (NAN, NAN) if row.empty else (float(row.mean_pct.iloc[0]), float(row.std_pct.iloc[0]))

    def stats(self, ds, which="final"):
        """{(mô hình, chỉ số): (trung bình %, độ lệch chuẩn %, n)}: điểm chính thức hoặc ở epoch tốt nhất."""
        if which == "final":
            rows = self.table[(self.table.dataset == ds) & (self.table.n > 0)]
            return {(r.model, r.metric): (r.mean_pct, r.std_pct, int(r.n)) for r in rows.itertuples()}
        found = {}
        for model, group in self.best[self.best.dataset == ds].groupby("model"):
            for metric in METRICS:
                values = 100 * group[metric]
                found[model, metric] = (values.mean(), spread(values), len(values))
        return found

    # ------------------------------------------------------------------ bảng và biểu đồ
    def score_table(self, ds):
        ours = self.stats(ds)
        models = self._present({m for m, _ in ours})
        rows = {self._label(m): {"n": ours[m, "acc"][2], **{label: fmt(*ours[m, k][:2]) for k, label in METRICS.items()}}
                for m in models}
        return pd.DataFrame(rows).T

    def paper_comparison(self, ds, which="final"):
        """Chênh lệch = nhóm − bài báo (điểm %); độ lệch tương đối = chênh lệch / bài báo × 100."""
        ours = self.stats(ds, which)
        rows = []
        for model in self._present({m for m, _ in ours}):
            if model not in self.cfg["refs"] and not any(k[:2] == (ds, model) for k in self.cfg["extra"]):
                continue
            for metric, label in METRICS.items():
                mean, std, n = ours[model, metric]
                p_mean, p_std = self.paper_ref(ds, model, metric)
                gap = mean - p_mean
                rows.append({"mô hình": self._label(model), "chỉ số": label, "n": n, "bài báo": fmt(p_mean, p_std),
                             "nhóm": fmt(mean, std), "chênh lệch (điểm %)": round(gap, 2),
                             "độ lệch tương đối (%)": round(gap / p_mean * 100, 2)})
        return pd.DataFrame(rows).set_index(["mô hình", "chỉ số"]) if rows else None

    def best_vs_final(self, ds):
        rows = self.best[self.best.dataset == ds]
        result = {}
        for model in self._present(rows.model):
            g = rows[rows.model == model]
            line = {"n": len(g), "epoch tốt nhất (tb)": round(g.best_epoch.mean(), 1)}
            for k, label in METRICS.items():
                line[f"{label} cuối"] = fmt(100 * g["final_" + k].mean(), spread(100 * g["final_" + k]))
                line[f"{label} tốt nhất"] = fmt(100 * g[k].mean(), spread(100 * g[k]))
            result[self._label(model)] = line
        return pd.DataFrame(result).T

    def internal_table(self, ds):
        rows = self.best[self.best.dataset == ds].dropna(subset=["silhouette"])
        result = {self._label(m): {"n": int((rows.model == m).sum()),
                                   **{label: fmt(rows[rows.model == m][k].mean(), spread(rows[rows.model == m][k]))
                                      for k, label in INTERNAL.items()}}
                  for m in self._present(rows.model)}
        return pd.DataFrame(result).T if result else None

    def bar_chart(self, ds, which="final", reference=False, title=""):
        ours = self.stats(ds, which)
        models = self._present({m for m, _ in ours})
        if not models:
            return
        x, width = np.arange(len(METRICS)), 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for i, model in enumerate(models):
            pos = x + (i - (len(models) - 1) / 2) * width
            means = [ours[model, k][0] for k in METRICS]
            stds = [0 if pd.isna(ours[model, k][1]) else ours[model, k][1] for k in METRICS]
            ax.bar(pos, means, width, yerr=stds, capsize=3, label=f"{model} (n={ours[model, 'acc'][2]})")
            ref = [self.paper_ref(ds, model, k)[0] for k in METRICS]
            if reference and not all(pd.isna(ref)):
                ax.scatter(pos, ref, marker="_", s=250, color="black", zorder=3)
        if reference:
            ax.scatter([], [], marker="_", s=250, color="black", label="bài báo")
        ax.set(xticks=x, xticklabels=list(METRICS.values()), ylabel="Điểm (%)",
               title=title or f"{self.cfg['figure']}: {ds.upper()}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        plt.show()

    def epoch_curve(self, ds, metric="acc"):
        rows = self.best[self.best.dataset == ds]
        if rows.empty:
            return
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for model in self._present(rows.model):
            curves = pd.DataFrame([{h["epoch"]: h[metric] for h in hist} for hist in rows[rows.model == model].history])
            ax.plot(curves.columns, 100 * curves.mean(), label=f"{model} (n={len(curves)})")
        ax.set(xlabel="bước fine-tune", ylabel=f"{METRICS[metric]} (%)",
               title=f"{ds.upper()}: {METRICS[metric]} trung bình qua các seed theo bước fine-tune")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        plt.show()

    def paired(self, ds):
        rows = self.pairs[(self.pairs.study == self.study) & (self.pairs.dataset == ds) & (self.pairs.n > 0)]
        if rows.empty:
            return None
        change = rows.pivot_table(index=["model", "reference"], columns="metric", values="mean_change_pp", sort=False)
        change = change.rename(columns=METRICS)[list(METRICS.values())]
        acc = rows[rows.metric == "acc"].set_index(["model", "reference"])[["n", "wins"]]
        return acc.rename(columns={"wins": "thắng (ACC)"}).join(change).round(2)

    def _title(self, ds):
        display(Markdown(f"#### {ds.upper()}"))

    def _formal_only(self):
        self.load()
        if self.mode == "smoke":
            if not getattr(self, "_noted", False):
                print("Chế độ smoke: so sánh và phân tích chỉ có ở review và formal.")
                self._noted = True
            return False
        return True

    # ------------------------------------------------------------------ ba phần của notebook
    def show_final(self):
        """Kết quả cuối: điểm chính thức sau bước fine-tune cuối và độ đo không cần nhãn."""
        self.load()
        if self.mode == "smoke":
            smoke = pd.read_csv(self.runs_root / "endpoints.csv")
            smoke = smoke[smoke.dataset.isin(self.datasets) & smoke.model.isin(self.cfg["order"])
                          & smoke.seed.isin(self.seeds)]
            print("Chạy thử: 1 epoch mỗi giai đoạn, điểm dạng tỉ lệ 0–1, không dùng để so sánh.")
            display(smoke[["dataset", "seed", "model", *METRICS]].round(4).reset_index(drop=True))
            return
        if self.study == "wiki" and self.mode != "review":
            from src.data import load_dataset
            g = load_dataset("wiki", offline=True)
            counts = np.bincount(g.labels)
            print(f"Wiki: {g.adjacency.shape[0]} nút, {g.features.shape[1]} đặc trưng, {g.edges} cạnh, "
                  f"{len(counts)} lớp; lớp nhỏ nhất {counts.min()} nút, lớn nhất {counts.max()} nút.")
        for ds in self.shown:
            self._title(ds)
            display(self.score_table(ds))
            self.bar_chart(ds)
            internal = self.internal_table(ds)
            if internal is not None:
                display(Markdown("Độ đo không cần nhãn, trên embedding cuối và nhãn cụm của K-means:"))
                display(internal)

    def show_paper(self):
        """So với bài báo: điểm chính thức, rồi điểm ở epoch tốt nhất (lạc quan, như mã gốc của tác giả)."""
        if not self._formal_only():
            return
        if not self.cfg["refs"]:
            print("Bài báo không chạy trên Wiki nên không có giá trị để so. Dưới đây là điểm chính thức "
                  "cạnh điểm ở epoch tốt nhất.")
        for ds in self.shown:
            self._title(ds)
            if self.cfg["refs"]:
                display(Markdown("**Điểm chính thức (sau bước cuối) so với bài báo**"))
                display(self.paper_comparison(ds))
                self.bar_chart(ds, reference=True, title=f"{self.cfg['figure']}: {ds.upper()}, vạch đen là bài báo")
            if (self.best.dataset == ds).any():
                display(Markdown("**Epoch tốt nhất (chọn theo ACC, dùng nhãn) cạnh điểm chính thức**"))
                display(self.best_vs_final(ds))
                if self.cfg["refs"]:
                    display(Markdown("**Epoch tốt nhất so với bài báo**"))
                    display(self.paper_comparison(ds, "best"))
        if self.best.empty:
            print("Chưa có file .best.json nên không có phần epoch tốt nhất "
                  "(chỉ có với các mô hình chạy bằng các notebook này; chế độ review không có).")

    def show_analysis(self):
        """Phân tích sơ bộ: thay đổi theo cặp trong cùng seed, kiểm tra nhận định, ACC theo bước."""
        if not self._formal_only():
            return
        for ds in self.shown:
            self._title(ds)
            pairs = self.paired(ds)
            if pairs is not None:
                display(Markdown("Thay đổi theo cặp trong cùng seed, `model − reference` (điểm %):"))
                display(pairs)
            if self.study == "dual":
                display(self._claims(ds))
            if self.study == "custom":
                self._paired_test(ds)
            self.epoch_curve(ds)
        if self.study == "paper":
            display(self._summary_gains())

    def _acc(self, ds, model):
        value = self.stats(ds).get((model, "acc"))
        return None if value is None else value[0]

    def _claims(self, ds):
        base, f, s, fs = (self._acc(ds, m) for m in ("DFCN", "Baseline-F", "Baseline-S", "Baseline-D"))
        check = lambda a, b, op: None if a is None or b is None else op(a, b)
        return pd.DataFrame({"nhận định của bài báo (ACC)": [
            "Baseline-S > Baseline", "Baseline-F-S ≥ Baseline-S", "Baseline-F-S ≥ Baseline-F",
            "Baseline-F < Baseline (bài báo: chỉ đúng trên DBLP, CORAFULL)"],
            "kết quả của nhóm": [check(s, base, float.__gt__), check(fs, s, float.__ge__),
                                 check(fs, f, float.__ge__), check(f, base, float.__lt__)]}).set_index(
            "nhận định của bài báo (ACC)")

    def _paired_test(self, ds):
        from scipy.stats import ttest_rel, wilcoxon
        if self.endpoints is None:
            return
        acc = self.endpoints[self.endpoints.dataset == ds].pivot(index="seed", columns="model", values="acc")
        if not {"DCRN-A", "Random-10"} <= set(acc.columns):
            return
        both = acc[["DCRN-A", "Random-10"]].dropna()
        if len(both) < 2:
            print("Cần ít nhất 2 seed có cả hai mô hình để kiểm định.")
            return
        diff = 100 * (both["Random-10"] - both["DCRN-A"])
        t = ttest_rel(both["Random-10"], both["DCRN-A"])
        text = f"Random-10 − DCRN-A: ACC {diff.mean():+.2f} điểm % trên {len(both)} seed; t ghép cặp p = {t.pvalue:.3f}"
        if (diff != 0).any():
            text += f"; Wilcoxon p = {wilcoxon(both['Random-10'], both['DCRN-A']).pvalue:.3f}"
        print(text)

    def _summary_gains(self):
        """Mức tăng ACC so với DFCN (Baseline) của nhóm và của bài báo, trên các tập đã có."""
        rows = {}
        for ds in self.shown:
            base_ours, base_paper = self._acc(ds, "DFCN"), self.paper_ref(ds, "DFCN", "acc")[0]
            for model in ("Baseline-P", "Baseline-D", "DCRN-A"):
                ours = self._acc(ds, model)
                if ours is None or base_ours is None:
                    continue
                rows[ds.upper(), self._label(model)] = {
                    "nhóm (điểm %)": round(ours - base_ours, 2),
                    "bài báo (điểm %)": round(self.paper_ref(ds, model, "acc")[0] - base_paper, 2)}
        if not rows:
            return "Chưa đủ mô hình để tính mức tăng so với DFCN."
        display(Markdown("Mức tăng ACC so với Baseline (DFCN), nhóm so với bài báo:"))
        return pd.DataFrame(rows).T

    # ------------------------------------------------------------------ W&B
    def sync_tables(self):
        if self.upload and self.sync_summary_tables:
            self.run("-m", "scripts.tracking_snapshot", "--output", self.out, "--wandb-online")
            entity = self.env.get("WANDB_ENTITY", "").strip() or runner.WANDB_ENTITY
            project = self.env.get("WANDB_PROJECT", "").strip() or runner.WANDB_PROJECT
            print(f"Đã đưa các bảng tổng hợp lên https://wandb.ai/{entity}/{project}")
        elif self.mode == "formal":
            print("sync_wandb = False: log W&B nằm offline ở", self.out / "wandb")
        else:
            print("Chỉ đưa lên W&B ở chế độ formal.")
