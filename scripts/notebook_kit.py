"""Phần code dùng chung cho các notebook trong notebooks/kaggle (Kaggle hoặc Colab).

Notebook chỉ đặt tham số rồi gọi:

    s = Session("paper", mode="formal", datasets=[...], ...)
    s.train()          # chạy scripts.best_epoch (DCRN theo bài báo, chỗ bài báo im lặng theo mã gốc)
    s.show_final()     # kết quả cuối
    s.show_paper()     # so sánh với bài báo (điểm chính thức và epoch tốt nhất)
    s.train_authors()  # notebook 02: chạy mã gốc của tác giả (with_authors=True)
    s.show_authors()   # notebook 02: so DCRN-A với mã gốc và bài báo
    s.train_view()     # notebook 02: kiểm chứng DCRN-A với L_R theo từng view (DBLP, AMAP, seed 0–2)
    s.show_view()
    s.show_analysis()  # phân tích sơ bộ
    s.sync_tables()    # đưa các bảng tổng hợp lên W&B

Không có gì trong file này ảnh hưởng tới huấn luyện: điểm do scripts.best_epoch tính. Notebook 01
không dùng file này; nó chạy scripts.formal của pipeline frozen.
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

from scripts.best_epoch import EDGE, EDGE_RANDOM, PIPELINE, VIEW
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
        order=["DCRN-A", "Random-10", EDGE, EDGE_RANDOM],
        refs={"DCRN-A": (4, "DCRN-A")},
        extra={},
        names={"DCRN-A": "theo nút, cosine", "Random-10": "theo nút, ngẫu nhiên",
               EDGE: "10% cạnh, cosine", EDGE_RANDOM: "10% cạnh, ngẫu nhiên"},
        figure="ablation tự thiết kế",
    ),
    "wiki": dict(order=["K-Means", "DFCN", "DCRN-A"], refs={}, extra={}, names={}, figure="Wiki"),
}


def fmt(mean, std=NAN):
    """Format a percentage as "mean ± std".

    Args:
        mean: Mean value, or NaN.
        std: Standard deviation, or NaN to print the mean only.

    Returns:
        Text with two decimals, or "—" for a missing mean.
    """
    if pd.isna(mean):
        return "—"
    return f"{mean:.2f}" if pd.isna(std) else f"{mean:.2f} ± {std:.2f}"


def spread(values):
    """Return the population standard deviation, or NaN for a single value.

    Args:
        values: Pandas series of scores.

    Returns:
        Standard deviation with ddof=0, or NaN.
    """
    return values.std(ddof=0) if len(values) > 1 else NAN


# Mã gốc của tác giả DCRN, chạy nguyên vẹn để so với pipeline (Session.train_authors).
AUTHORS_REPO = "https://github.com/yueliu1999/DCRN.git"
AUTHORS_COMMIT = "189f6f389a3e4f13d4b855b0d1035560238ecbf8"
AUTHORS_DATASETS = ("dblp", "cite", "acm", "amap")  # tác giả chỉ phát hành trọng số pretrain cho 4 tập này
AUTHORS = {"acc": "acc", "nmi": "nmi", "ari": "ari", "macro_f1": "f1"}  # tên chỉ số của nhóm -> của mã gốc


def authors_prepare(folder):
    """Clone the authors' code at the pinned commit and install its extra dependency.

    Args:
        folder: Directory that will hold the clone (created if missing).

    Returns:
        Path of the clone, checked out at AUTHORS_COMMIT.

    Raises:
        RuntimeError: If an existing clone is at another commit.
    """
    code = Path(folder).resolve()
    if not (code / ".git").exists():
        code.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", AUTHORS_REPO, str(code)], check=True)
        subprocess.run(["git", "-C", str(code), "checkout", "-q", AUTHORS_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != AUTHORS_COMMIT:
        raise RuntimeError(f"{code} đang ở commit {head}, cần {AUTHORS_COMMIT}.")
    if find_spec("munkres") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "munkres==1.1.4"], check=True)
    return code


def authors_place(code, name):
    """Put one dataset where the authors' loader expects it.

    The archive is the pipeline's hash-checked copy of the source the authors'
    README points to (Awesome Deep Graph Clustering); its three arrays are written
    unchanged to dataset/<name>/<name>_{adj,feat,label}.npy.

    Args:
        code: Path of the authors' clone.
        name: One of AUTHORS_DATASETS.

    Returns:
        Path of the dataset folder inside the clone.
    """
    from zipfile import ZipFile

    from src.data.download import DATASETS as SPECS, download

    folder = Path(code) / "dataset" / name
    targets = {part: folder / f"{name}_{part}.npy" for part in ("adj", "feat", "label")}
    if not all(path.exists() for path in targets.values()):
        prefix = "citeseer/citeseer" if name == "cite" else name
        folder.mkdir(parents=True, exist_ok=True)
        with ZipFile(download(SPECS[name])) as archive:
            for part, path in targets.items():
                path.write_bytes(archive.read(f"{prefix}_{part}.npy"))
    return folder


def authors_worker(code, name, seed, epochs, path):
    """Run main.py of the authors' code in this process and write the result file.

    Only the clustering function that the training loop calls after every epoch
    is wrapped, to record each epoch's scores; the algorithm, preprocessing,
    pretrained weights and hyperparameters are the authors'.

    Args:
        code: Path of the authors' clone.
        name: Dataset name.
        seed: Random seed passed to the authors' setup_seed.
        epochs: Training epochs.
        path: Result JSON to write.

    Returns:
        None.

    Raises:
        RuntimeError: If the recorded best epoch differs from what the code returns.
    """
    import runpy
    import time

    import torch

    code = Path(code).resolve()
    os.chdir(code)
    sys.path.insert(0, str(code))
    sys.argv = ["main.py", "--name", name, "--seed", str(seed), "--epoch", str(epochs)]
    import opt  # mã gốc đọc sys.argv khi import

    opt.args.cuda = torch.cuda.is_available()  # cờ --cuda của mã gốc không tắt được từ dòng lệnh
    import train

    history, clustering = [], train.clustering

    def recorded(Z, y):
        result = clustering(Z, y)
        history.append([float(v) for v in result[:4]])
        return result

    train.clustering = recorded  # lần gọi lúc khởi tạo tâm cụm nằm trong utils nên không bị ghi
    start = time.time()
    runpy.run_path("main.py", run_name="__main__")
    best = max(range(len(history)), key=lambda i: history[i][0])  # như mã gốc: ACC cao nhất, gặp trước thì giữ
    reported = [opt.args.acc, opt.args.nmi, opt.args.ari, opt.args.f1]
    if [round(v, 10) for v in reported] != [round(v, 10) for v in history[best]]:
        raise RuntimeError("Điểm ghi lại không khớp điểm mã gốc trả về.")
    names = list(AUTHORS.values())
    Path(path).write_text(json.dumps({
        "dataset": name, "seed": seed, "epochs": epochs, "commit": AUTHORS_COMMIT,
        "device": str(opt.args.device), "torch": torch.__version__, "seconds": round(time.time() - start, 1),
        "best_epoch": best + 1,
        "best": {m: 100 * v for m, v in zip(names, reported)},
        "final": {m: 100 * v for m, v in zip(names, history[-1])},
        "acc_curve": [100 * h[0] for h in history],
    }, indent=1), encoding="utf-8")


def authors_wandb(path):
    """Upload one stored run of the authors' code to W&B and mark it as uploaded.

    The run goes to the pipeline's project (WANDB_ENTITY and WANDB_PROJECT
    override the defaults) in group "authors": ACC per epoch as the history, the
    best-epoch and final scores as the summary. A run already marked online is
    skipped.

    Args:
        path: Result JSON written by authors_worker.

    Returns:
        None. Adds wandb_id and wandb_mode to the file.
    """
    import wandb

    path = Path(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("wandb_mode") == "online":
        return
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT", "").strip() or runner.WANDB_PROJECT,
        entity=os.environ.get("WANDB_ENTITY", "").strip() or runner.WANDB_ENTITY,
        group="authors", job_type="authors-code", mode="online", save_code=False,
        name=f"{record['dataset']}-authors-{record['seed']}",
        config={k: v for k, v in record.items() if k not in ("best", "final", "acc_curve", "wandb_id", "wandb_mode")}
        | {"source": AUTHORS_REPO},
    ) as run:
        for epoch, acc in enumerate(record["acc_curve"], start=1):
            run.log({"acc": acc}, step=epoch)
        run.summary.update({f"best/{m}": v for m, v in record["best"].items()}
                           | {f"final/{m}": v for m, v in record["final"].items()}
                           | {"best_epoch": record["best_epoch"]})
        record["wandb_id"], record["wandb_mode"] = run.id, "online"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")


def authors_collect(folder):
    """Read every stored run of the authors' code.

    Args:
        folder: Folder holding <dataset>/seed-<seed>.json.

    Returns:
        DataFrame with one row per run: dataset, seed, epochs, best_epoch,
        best_<metric>, final_<metric> (in %), seconds and acc_curve.
    """
    rows = []
    for path in sorted(Path(folder).glob("*/seed-*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows.append(dict(dataset=r["dataset"], seed=r["seed"], epochs=r["epochs"], best_epoch=r["best_epoch"],
                         **{"best_" + m: r["best"][m] for m in AUTHORS.values()},
                         **{"final_" + m: r["final"][m] for m in AUTHORS.values()},
                         seconds=r["seconds"], acc_curve=r["acc_curve"]))
    columns = ["dataset", "seed", "epochs", "best_epoch", *("best_" + m for m in AUTHORS.values()),
               *("final_" + m for m in AUTHORS.values()), "seconds", "acc_curve"]
    return pd.DataFrame(rows, columns=columns)


def paper_dcrn(paper, ds, metric):
    """Return DCRN's published score (Baseline-P-D in Table 4).

    Args:
        paper: DataFrame of configs/paper_scores.csv.
        ds: Dataset key.
        metric: "acc", "nmi", "ari" or "macro_f1".

    Returns:
        Tuple (mean_pct, std_pct), NaN if the paper gives no value.
    """
    row = paper[(paper.table == 4) & (paper.dataset == ds) & (paper.model == "DCRN-A") & (paper.metric == metric)]
    return (NAN, NAN) if row.empty else (float(row.mean_pct.iloc[0]), float(row.std_pct.iloc[0]))


def authors_stats(runs, ds, which):
    """Summarize the authors' code runs of one dataset.

    Args:
        runs: DataFrame from authors_collect.
        ds: Dataset key.
        which: "best" (the authors' reporting: epoch with the highest ACC) or
            "final" (after the last epoch, as the pipeline reports).

    Returns:
        Dict from metric to (mean_pct, std_pct, n).
    """
    g = runs[runs.dataset == ds]
    return {m: (g[f"{which}_{a}"].mean(), spread(g[f"{which}_{a}"]), len(g)) for m, a in AUTHORS.items()}


def authors_comparison(runs, paper, ds, ours):
    """Compare the authors' code and our DCRN-A with the paper on one dataset.

    Each score column is followed by its relative error to the paper,
    (score − paper) / paper × 100.

    Args:
        runs: DataFrame from authors_collect.
        paper: DataFrame of configs/paper_scores.csv.
        ds: Dataset key.
        ours: Dict {"best": stats, "final": stats} of our DCRN-A, where stats maps
            metric to (mean_pct, std_pct, n).

    Returns:
        DataFrame with one row per metric.
    """
    columns = [("mã gốc, tốt nhất", authors_stats(runs, ds, "best")),
               ("mã gốc, cuối", authors_stats(runs, ds, "final")),
               ("nhóm, tốt nhất", ours["best"]), ("nhóm, cuối", ours["final"])]
    rows = {}
    for metric, label in METRICS.items():
        p_mean, p_std = paper_dcrn(paper, ds, metric)
        line = {"bài báo": fmt(p_mean, p_std)}
        for name, stats in columns:
            mean, std, n = stats.get(metric, (NAN, NAN, 0))
            line[f"{name} (n={n})"] = fmt(mean, std)
            line[f"{name}: Δ%"] = round((mean - p_mean) / p_mean * 100, 2) if n else NAN
        rows[label] = line
    return pd.DataFrame(rows).T


def authors_line(result):
    """Format one run of the authors' code as a log line.

    Args:
        result: Dict stored by authors_worker.

    Returns:
        One line with the best-epoch and final scores.
    """
    score = lambda d: " ".join(f"{METRICS[m]} {d[a]:.2f}" for m, a in AUTHORS.items())
    return (f"{result['dataset']} seed {result['seed']} mã gốc: epoch tốt nhất {result['best_epoch']}: "
            f"{score(result['best'])} | epoch cuối: {score(result['final'])}")


def authors_curve(runs, paper, datasets):
    """Plot the authors' ACC per epoch, averaged over seeds, one panel per dataset.

    Args:
        runs: DataFrame from authors_collect.
        paper: DataFrame of configs/paper_scores.csv.
        datasets: Dataset keys to plot.

    Returns:
        None. Shows the figure.
    """
    shown = [ds for ds in datasets if (runs.dataset == ds).any()]
    if not shown:
        return
    fig, axes = plt.subplots(1, len(shown), figsize=(3.2 * len(shown), 2.8), squeeze=False)
    for ax, ds in zip(axes[0], shown):
        curves = np.array(runs[runs.dataset == ds].acc_curve.tolist())
        ax.plot(np.arange(1, curves.shape[1] + 1), curves.mean(0), color="#257de0", lw=1.5)
        ax.axhline(paper_dcrn(paper, ds, "acc")[0], color="#191919", lw=0.8, ls="--")
        ax.set(title=f"{ds.upper()} (n={len(curves)})", xlabel="epoch")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axes[0][0].set_ylabel("ACC (%)")
    fig.suptitle("Mã gốc: ACC trung bình qua các seed theo epoch; vạch đứt là bài báo", fontsize=10)
    fig.tight_layout()
    plt.show()


class Session:
    """Run one study from a notebook and show its results.

    Args:
        study: "paper", "dual", "custom" or "wiki" (see scripts.formal.STUDIES).
        mode: "formal" trains with the paper schedule, "smoke" runs one epoch,
            "review" reads the tables stored in the repository.
        datasets: Dataset keys to run; None runs every dataset of the study.
        first_seed: First seed, in 0-9.
        last_seed: Last seed, inclusive.
        best_every: Scoring interval for the best-epoch report.
        best_every_large: Scoring interval on PUBMED and CORAFULL.
        wandb_api_key: W&B key; empty reads the environment or notebook secrets.
        wandb_entity: W&B entity; empty uses the pipeline default.
        wandb_project: W&B project; empty uses dcrn-reproduction.
        sync_wandb: Upload runs to W&B in formal mode.
        sync_summary_tables: Upload the summary tables in sync_tables().
        run_attributes: Also run the K-means control on raw attributes.
        with_authors: Let train_authors() run the authors' code (study "paper").
        resume_from: Output folder of an earlier session to continue from.
        save_to_drive: On Colab, store results in Google Drive.

    Raises:
        ValueError: If src/ differs from the frozen code or an argument is invalid.
        RuntimeError: If formal mode needs a W&B key and none is found.
    """
    def __init__(self, study, *, mode="smoke", datasets=None, first_seed=0, last_seed=9, best_every=10, best_every_large=50,
                 wandb_api_key="", wandb_entity="", wandb_project="", sync_wandb=True,
                 sync_summary_tables=True, run_attributes=False, with_authors=False, resume_from="",
                 save_to_drive=True):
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
        self.with_authors = with_authors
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
        tag = PIPELINE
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
        """Run a Python command, logging everything and printing only RESULT lines.

        Args:
            *args: Arguments after "python -u", e.g. "-m", "scripts.formal", ...
            **extra_env: Extra environment variables for the child process.

        Returns:
            None. The full output is appended to out/logs/<study>.log.

        Raises:
            RuntimeError: If the command fails; the last 30 log lines are printed.
        """
        child = {**self.env, "WANDB_MODE": "online" if "--wandb-online" in args else "offline", **extra_env}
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
        """Train the selected models; completed models are skipped.

        Runs scripts.best_epoch for the chosen datasets and seeds. With
        run_attributes in formal mode, also runs the raw-attribute K-means control
        and rebuilds the tables. Does nothing in review mode.

        Returns:
            None. Prints one line per model and where the results were saved.
        """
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
            self.run("-m", "scripts.best_epoch", "--summarize", "--output", self.out)
        saved = self.out / "runs/smoke/endpoints.csv" if self.mode == "smoke" else self.out / f"{self.study}.csv"
        print(f"Đã lưu kết quả ở {saved}. Log đầy đủ: {self.out / 'logs' / (self.study + '.log')}")
        self.loaded = False

    # ------------------------------------------------------------------ đọc kết quả
    @property
    def runs_root(self):
        """Folder holding runs/: the smoke subfolder in smoke mode, else the output root."""
        return self.out / "runs/smoke" if self.mode == "smoke" else self.out

    def load(self):
        """Read the summary tables and best-epoch files once.

        Sets table, pairs, endpoints, best and shown (datasets with results), and
        prints the datasets that have no results yet.

        Returns:
            None.
        """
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
        """Return the published score of a model.

        Args:
            ds: Dataset key.
            model: Pipeline model name.
            metric: "acc", "nmi", "ari" or "macro_f1".

        Returns:
            Tuple (mean_pct, std_pct), NaN where the paper gives no value.
        """
        if (ds, model, metric) in self.cfg["extra"]:
            return self.cfg["extra"][ds, model, metric]
        if model not in self.cfg["refs"]:
            return NAN, NAN
        number, name = self.cfg["refs"][model]
        p = self.paper
        row = p[(p.table == number) & (p.dataset == ds) & (p.model == name) & (p.metric == metric)]
        return (NAN, NAN) if row.empty else (float(row.mean_pct.iloc[0]), float(row.std_pct.iloc[0]))

    def stats(self, ds, which="final"):
        """Collect our scores of one dataset.

        Args:
            ds: Dataset key.
            which: "final" for the official endpoint, "best" for the best epoch.

        Returns:
            Dict from (model, metric) to (mean_pct, std_pct, n).
        """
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
        """Return the official scores of one dataset as a table.

        Args:
            ds: Dataset key.

        Returns:
            DataFrame with one row per model: n and "mean ± std" for each metric.
        """
        ours = self.stats(ds)
        models = self._present({m for m, _ in ours})
        rows = {self._label(m): {"n": ours[m, "acc"][2], **{label: fmt(*ours[m, k][:2]) for k, label in METRICS.items()}}
                for m in models}
        return pd.DataFrame(rows).T

    def paper_comparison(self, ds, which="final"):
        """Compare our scores with the paper on one dataset.

        Gap = ours − paper in percentage points; relative error = gap / paper × 100.

        Args:
            ds: Dataset key.
            which: "final" or "best".

        Returns:
            DataFrame indexed by (model, metric), or None if the paper reports
            no model of this study.
        """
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
        """Put the best-epoch scores next to the official ones.

        Args:
            ds: Dataset key.

        Returns:
            DataFrame with one row per model: n, mean best epoch, and final and
            best "mean ± std" for each metric.
        """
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
        """Return the label-free scores on the final embedding.

        Args:
            ds: Dataset key.

        Returns:
            DataFrame of Silhouette, Davies–Bouldin and Calinski–Harabasz per
            model, or None if they were not recorded.
        """
        rows = self.best[self.best.dataset == ds].dropna(subset=["silhouette"])
        result = {self._label(m): {"n": int((rows.model == m).sum()),
                                   **{label: fmt(rows[rows.model == m][k].mean(), spread(rows[rows.model == m][k]))
                                      for k, label in INTERNAL.items()}}
                  for m in self._present(rows.model)}
        return pd.DataFrame(result).T if result else None

    def bar_chart(self, ds, which="final", reference=False, title=""):
        """Plot the scores of every model, optionally with the paper's values.

        Args:
            ds: Dataset key.
            which: "final" or "best".
            reference: Mark the published means with black ticks.
            title: Chart title; empty uses the study's default.

        Returns:
            None. Shows the figure.
        """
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
        """Plot a metric averaged over seeds at each scored step.

        Args:
            ds: Dataset key.
            metric: "acc", "nmi", "ari" or "macro_f1".

        Returns:
            None. Shows the figure.
        """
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
        """Return paired changes against the reference model within each seed.

        Args:
            ds: Dataset key.

        Returns:
            DataFrame indexed by (model, reference) with n, seeds won on ACC and
            the mean change of each metric in points, or None.
        """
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
        """Show the official scores, a bar chart and the label-free scores.

        Returns:
            None. In smoke mode, shows the smoke endpoints instead.
        """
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
        """Show the comparison with the paper, then the best-epoch scores.

        Returns:
            None.
        """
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
        """Show paired changes, checks of the paper's claims and the ACC curves.

        Returns:
            None.
        """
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

    # Các cặp so sánh của ablation tự thiết kế: (mô hình, mốc, ý nghĩa).
    CUSTOM_PAIRS = (
        ("Random-10", "DCRN-A", "cách của mã gốc: ngẫu nhiên − cosine"),
        (EDGE_RANDOM, EDGE, "bỏ 10% cạnh: ngẫu nhiên − cosine"),
        (EDGE, "DCRN-A", "bỏ 10% cạnh theo cosine − gần như không bỏ"),
        (EDGE_RANDOM, "DCRN-A", "bỏ 10% cạnh ngẫu nhiên − gần như không bỏ"),
    )

    def _links_removed(self, ds):
        """Return the mean number of removed links per model of one dataset, from the run records."""
        rows = {}
        for model in self.cfg["order"]:
            counts, total = [], None
            for path in (self.runs_root / "runs" / ds).glob(f"*/seed-*/{model}.json"):
                record = json.loads(path.read_text())
                counts.append(record.get("links_removed"))
                total = record.get("links_total", total)
            counts = [c for c in counts if c is not None]
            if counts:
                rows[self._label(model)] = {"liên kết bị bỏ (tb)": round(float(np.mean(counts)), 1),
                                            "tổng liên kết": total}
        if not rows:
            return None
        table = pd.DataFrame(rows).T
        # Lần chạy cũ không ghi links_total; mọi mô hình của một tập có cùng tổng.
        table["tổng liên kết"] = table["tổng liên kết"].fillna(table["tổng liên kết"].max())
        return table

    def _paired_test(self, ds):
        """Print the paired ACC tests of the custom ablation and the removed links per model.

        Args:
            ds: Dataset key.

        Returns:
            None.
        """
        from scipy.stats import ttest_rel, wilcoxon
        links = self._links_removed(ds)
        if links is not None:
            display(Markdown("Số liên kết có hướng thực sự bị bỏ, trung bình qua các seed:"))
            display(links)
        if self.endpoints is None:
            return
        acc = self.endpoints[self.endpoints.dataset == ds].pivot(index="seed", columns="model", values="acc")
        rows = {}
        for model, ref, meaning in self.CUSTOM_PAIRS:
            if not {model, ref} <= set(acc.columns):
                continue
            both = acc[[model, ref]].dropna()
            if len(both) < 2:
                continue
            diff = 100 * (both[model] - both[ref])
            row = {"ý nghĩa": meaning, "n": len(both), "ΔACC (điểm %)": round(diff.mean(), 2),
                   "thắng": f"{int((diff > 0).sum())}/{len(both)}", "t ghép cặp p": NAN, "Wilcoxon p": NAN}
            if (diff != 0).any():
                row["t ghép cặp p"] = round(ttest_rel(both[model], both[ref]).pvalue, 4)
                row["Wilcoxon p"] = round(wilcoxon(both[model], both[ref]).pvalue, 4)
            rows[f"{model} − {ref}"] = row
        if rows:
            display(Markdown("Kiểm định ghép cặp trên ACC cuối (cùng seed, cùng checkpoint). "
                             "p trống: mọi chênh lệch bằng 0."))
            display(pd.DataFrame(rows).T)
        else:
            print("Cần ít nhất 2 seed có cả hai mô hình của một cặp để kiểm định.")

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

    # ------------------------------------------------------------------ kiểm chứng L_R theo từng view
    def train_view(self, datasets=("dblp", "amap"), seeds=(0, 1, 2)):
        """Train DCRN-A-V, DCRN-A with the propagation loss computed per view.

        Everything else (pretrained checkpoint, centers, noise, schedule) is the
        same as DCRN-A of the same seed, so the two differ only in L_R. Finished
        runs are skipped. Smoke mode runs only the first seed.

        Args:
            datasets: Dataset keys, by default the two where DCRN-A collapsed.
            seeds: Seeds to run.

        Returns:
            None. Prints one line per run.
        """
        self.view_datasets = list(datasets)
        self.view_seeds = list(seeds)[:1] if self.mode == "smoke" else list(seeds)
        if self.mode == "review":
            print("Chế độ review: không huấn luyện.")
            return
        options = ["--smoke", "--no-wandb"] if self.mode == "smoke" else ["--wandb-online"] if self.upload else []
        print(f"Chạy {VIEW}: {', '.join(self.view_datasets)}; seed {', '.join(map(str, self.view_seeds))}. "
              "Lần chạy đã có kết quả thì bỏ qua.")
        self.run("-m", "scripts.best_epoch", "--study", "paper", "--models", VIEW,
                 "--datasets", *self.view_datasets, "--seeds", *self.view_seeds, "--device", self.device,
                 "--output", self.out, *options,
                 BEST_EVERY=str(self.best_every), BEST_EVERY_LARGE=str(self.best_every_large))
        self.loaded = False

    def _view_runs(self):
        rows = []
        for ds in self.view_datasets:
            for seed in self.view_seeds:
                folder = self.runs_root / "runs" / ds / str(seed) / f"seed-{seed}"
                for model in ("DFCN", "Baseline-D", "DCRN-A", VIEW):
                    path = folder / f"{model}.best.json"
                    if path.exists():
                        r = json.loads(path.read_text())
                        rows.append(dict(dataset=ds, seed=seed, model=model, best_epoch=r["best"]["epoch"],
                                         best_acc=100 * r["best"]["acc"], history=r["history"],
                                         **{m: 100 * r["final"][m] for m in METRICS}))
        return pd.DataFrame(rows)

    def show_view(self):
        """Compare DCRN-A-V with DCRN-A, Baseline-D, DFCN and the paper, seed by seed.

        Shows, per dataset, the final scores (mean ± std over the chosen seeds),
        the best-epoch ACC, the paired ACC change of DCRN-A-V over DCRN-A, and
        the ACC curve over fine-tuning epochs.

        Returns:
            None.
        """
        if not hasattr(self, "view_datasets"):
            print("Chạy s.train_view() trước.")
            return
        runs = self._view_runs()
        if runs.empty:
            print("Chưa có kết quả.")
            return
        if self.mode == "smoke":
            print("Chạy thử: rất ít epoch, điểm không dùng để so sánh.")
        names = {"DCRN-A": "DCRN-A (L_R trên Z hợp nhất, Ã)", VIEW: f"{VIEW} (L_R theo từng view)"}
        for ds in self.view_datasets:
            here = runs[runs.dataset == ds]
            if here.empty:
                continue
            display(Markdown(f"#### {ds.upper()} (seed {', '.join(map(str, sorted(here.seed.unique())))})"))
            table = {}
            for model in ("DFCN", "Baseline-D", "DCRN-A", VIEW):
                g = here[here.model == model]
                if g.empty:
                    continue
                table[names.get(model, model)] = {
                    "n": len(g), **{label + " cuối": fmt(g[m].mean(), spread(g[m])) for m, label in METRICS.items()},
                    "ACC tốt nhất": fmt(g.best_acc.mean(), spread(g.best_acc)),
                    "epoch tốt nhất (tb)": round(g.best_epoch.mean(), 1)}
            mean, std = self.paper_ref(ds, "DCRN-A", "acc")
            columns = next(iter(table.values())).keys()
            table["Bài báo (Baseline-P-D)"] = {k: 10 if k == "n" else fmt(mean, std) if k == "ACC cuối" else ""
                                               for k in columns}
            display(pd.DataFrame(table).T)
            pair = here[here.model.isin(["DCRN-A", VIEW])].pivot(index="seed", columns="model", values="acc")
            if {"DCRN-A", VIEW} <= set(pair.columns):
                delta = (pair[VIEW] - pair["DCRN-A"]).dropna()
                print(f"{VIEW} − DCRN-A theo cặp (ACC cuối, cùng seed): {delta.mean():+.2f} điểm, "
                      f"thắng {int((delta > 0).sum())}/{len(delta)} seed.")
            fig, ax = plt.subplots(figsize=(8, 3.4))
            for model in ("Baseline-D", "DCRN-A", VIEW):
                g = here[here.model == model]
                if g.empty:
                    continue
                curves = pd.DataFrame([{h["epoch"]: h["acc"] for h in hist} for hist in g.history])
                ax.plot(curves.columns, 100 * curves.mean(), label=f"{names.get(model, model)} (n={len(curves)})")
            if not np.isnan(mean):
                ax.axhline(mean, color="grey", linestyle="--", linewidth=1, label="bài báo, DCRN-A")
            ax.set(xlabel="epoch fine-tune", ylabel="ACC (%)",
                   title=f"{ds.upper()}: ACC trung bình qua các seed theo epoch")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            plt.show()

    # ------------------------------------------------------------------ mã gốc của tác giả
    @property
    def authors_root(self):
        """Folder of the authors' code runs, kept with the other outputs so resume_from carries it."""
        return self.runs_root / "authors"

    def train_authors(self):
        """Run the authors' code (yueliu1999/DCRN @ 189f6f3) on the selected datasets and seeds.

        Each run executes in its own process and stores both the authors' score
        (best epoch) and the score after the last epoch. Finished runs are skipped.
        In formal mode with W&B on, each run is also uploaded (group "authors")
        once. Smoke mode runs 3 epochs into the smoke folder.

        Returns:
            None. Prints one line per run.
        """
        if self.mode == "review" or not self.with_authors:
            print("Bỏ qua mã gốc (chế độ review hoặc with_authors = False).")
            return
        datasets = [ds for ds in self.datasets if ds in AUTHORS_DATASETS]
        epochs = 3 if self.mode == "smoke" else 400
        code = authors_prepare(Path(tempfile.gettempdir()) / "dcrn-authors")  # ngoài output cho gọn
        print(f"Chạy mã gốc commit {AUTHORS_COMMIT[:7]}: {', '.join(datasets)}; seed {self.seeds[0]}–{self.seeds[-1]}; "
              f"{epochs} epoch. Lần chạy đã có kết quả thì bỏ qua.")
        log = self.out / "logs" / "authors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        for ds in datasets:
            authors_place(code, ds)
            for seed in self.seeds:
                path = self.authors_root / ds / f"seed-{seed}.json"
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    done = subprocess.run(
                        [sys.executable, "-u", "-m", "scripts.notebook_kit", "--authors", str(code), ds, str(seed),
                         str(epochs), str(path)], cwd=PROJECT, capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
                    with log.open("a", encoding="utf-8") as stream:
                        stream.write(done.stdout + done.stderr)
                    if done.returncode or not path.exists():
                        print("\n".join((done.stdout + done.stderr).splitlines()[-30:]))
                        raise RuntimeError(f"Mã gốc lỗi ở {ds} seed {seed}, log đầy đủ ở {log}")
                if self.upload:
                    self.run("-m", "scripts.notebook_kit", "--authors-wandb", path, WANDB_MODE="online")
                print(authors_line(json.loads(path.read_text(encoding="utf-8"))), flush=True)

    def show_authors(self):
        """Compare DCRN-A with the authors' code and the paper.

        Returns:
            None. Shows one table per dataset, an ACC bar chart and the authors'
            ACC curves.
        """
        if not self._formal_only():
            return
        runs = authors_collect(self.authors_root)
        runs = runs[runs.epochs == 400]
        shown = [ds for ds in self.shown if (runs.dataset == ds).any()]
        if not shown:
            print("Chưa có lần chạy nào của mã gốc: đặt with_authors = True rồi chạy ô train_authors().")
            return
        labels = ["bài báo", "mã gốc, tốt nhất", "mã gốc, cuối", "nhóm, tốt nhất", "nhóm, cuối"]
        bars = {label: [] for label in labels}
        for ds in shown:
            self._title(ds)
            ours = {which: {m: v for (model, m), v in self.stats(ds, which).items() if model == "DCRN-A"}
                    for which in ("best", "final")}
            display(authors_comparison(runs, self.paper, ds, ours))
            values = [paper_dcrn(self.paper, ds, "acc")[0], authors_stats(runs, ds, "best")["acc"][0],
                      authors_stats(runs, ds, "final")["acc"][0],
                      ours["best"].get("acc", (NAN,))[0], ours["final"].get("acc", (NAN,))[0]]
            for label, value in zip(labels, values):
                bars[label].append(value)
        x, width = np.arange(len(shown)), 0.16
        colors = ["#191919", "#257de0", "#84b9f3", "#f47230", "#f8b48f"]
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for i, (label, color) in enumerate(zip(labels, colors)):
            ax.bar(x + (i - 2) * width, bars[label], width * 0.9, color=color, label=label)
        ax.set(xticks=x, xticklabels=[ds.upper() for ds in shown], ylabel="ACC (%)",
               title="DCRN: bài báo, mã gốc của tác giả và cài đặt của nhóm")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        plt.show()
        authors_curve(runs, self.paper, shown)

    # ------------------------------------------------------------------ W&B
    def sync_tables(self):
        """Upload the summary tables to W&B with scripts.best_epoch --snapshot.

        Returns:
            None. Does nothing outside formal mode or when syncing is disabled.
        """
        if self.upload and self.sync_summary_tables:
            self.run("-m", "scripts.best_epoch", "--snapshot", "--output", self.out, "--wandb-online")
            entity = self.env.get("WANDB_ENTITY", "").strip() or runner.WANDB_ENTITY
            project = self.env.get("WANDB_PROJECT", "").strip() or runner.WANDB_PROJECT
            print(f"Đã đưa các bảng tổng hợp lên https://wandb.ai/{entity}/{project}")
        elif self.mode == "formal":
            print("sync_wandb = False: log W&B nằm offline ở", self.out / "wandb")
        else:
            print("Chỉ đưa lên W&B ở chế độ formal.")


if __name__ == "__main__":
    # Session.train_authors chạy mỗi lần chạy mã gốc trong một tiến trình riêng qua lệnh này.
    if len(sys.argv) == 7 and sys.argv[1] == "--authors":
        authors_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    elif len(sys.argv) == 3 and sys.argv[1] == "--authors-wandb":
        authors_wandb(sys.argv[2])
    else:
        raise SystemExit("Dùng: python -m scripts.notebook_kit --authors CODE DATASET SEED EPOCHS OUT_JSON\n"
                         "      python -m scripts.notebook_kit --authors-wandb OUT_JSON")
