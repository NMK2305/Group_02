"""Sinh các notebook gọn trong notebooks/kaggle; toàn bộ logic nằm ở scripts/notebook_kit.py.

    python -m scripts.make_kaggle_notebooks
    python -m scripts.make_kaggle_notebooks --with-key-dir notebooks/kaggle/local   # cần biến môi trường WANDB_API_KEY

Bản thường để ô WANDB_API_KEY trống (an toàn để commit). Với --with-key-dir, sinh thêm một bản có điền
key vào thư mục đó; thư mục này phải nằm ngoài git (ví dụ thêm vào .git/info/exclude).
"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle"

HOW_TO = """**Cách chạy trên Kaggle.** *File → Import Notebook* để tải notebook lên; trong *Settings* bật **Internet** và chọn **GPU**; thêm Secret `WANDB_API_KEY` (*Add-ons → Secrets*) hoặc điền vào ô thiết lập; rồi *Run All*. Notebook tự `git clone` nhánh `feat/experiments`, kiểm tra mã băm của `src/`, tải dữ liệu và ghi kết quả vào `/kaggle/working/dcrn/`. Chạy tiếp ở phiên sau: *Save Version*, gắn output đó làm input và đặt `resume_from`. Trên Colab cũng chạy được; kết quả lưu ở `MyDrive/DCRN/`.

**Như bài báo.** Mỗi mô hình chạy 10 lần (seed 0–9), báo cáo trung bình ± độ lệch chuẩn. Trong cùng một seed mọi mô hình dùng chung checkpoint pretrain, và mô hình đã chạy ở notebook khác được dùng lại. Mục *Khác với bài báo và mã gốc* bên dưới liệt kê những chỗ chưa giống.

**Độ đo.** Có nhãn thật: ACC (ghép Hungarian), NMI, ARI, kèm macro F1 như bài báo. Không cần nhãn, trên embedding cuối: Silhouette, Davies–Bouldin, Calinski–Harabasz. Điểm *chính thức* là sau bước fine-tune cuối. Điểm ở *epoch tốt nhất* (chấm mỗi `best_every` bước, PUBMED và CORAFULL mỗi `best_every_large` bước, giữ mốc có ACC cao nhất, như mã gốc của tác giả) dùng nhãn để chọn nên lạc quan, chỉ để so với bài báo.

Code nằm ở `scripts/notebook_kit.py` và `scripts/best_epoch.py`; huấn luyện là `scripts.formal` của pipeline."""

DIFFERENCES = """## Khác với bài báo và mã gốc
Đối chiếu với `paper/DCRN.pdf` và mã gốc của tác giả ([yueliu1999/DCRN, commit 189f6f3](https://github.com/yueliu1999/DCRN/tree/189f6f3)). Pipeline giữ nguyên các điểm khác này; cần nêu khi so sánh với số của bài báo.

**Giống bài báo và mã gốc**
- Dữ liệu: 6 tập khớp Bảng 2 về số nút, đặc trưng, cạnh và lớp (riêng PUBMED: 44.324 cạnh, Bảng 2 ghi 44.325).
- Độ đo: ACC và macro F1 sau ghép Hungarian (Munkres), NMI chuẩn hoá `arithmetic`, ARI; K-means 20 lần khởi tạo.
- Siêu tham số: lr (1e-3 AMAP, 1e-4 DBLP, 5e-5 ACM, 1e-5 CITE/PUBMED/CORAFULL), α (0.1 PUBMED, 0.2 còn lại), λ = 10, γ = 1e3, K = số cụm; pretrain 30 epoch, ghép 100 epoch, 400 bước fine-tune; 10 lần chạy.

**Khác**

| Điểm | Mã gốc của tác giả | Pipeline của nhóm |
|---|---|---|
| PCA đầu vào | DBLP 50 chiều; ACM, CITE, AMAP 100 chiều | DBLP 50 chiều; ACM, CITE, AMAP giữ thuộc tính gốc |
| Chuẩn hoá đồ thị (IGAE, tái tạo) | theo hàng, có self-loop | đối xứng, có self-loop |
| Trọng số pretrain | trọng số pretrain có sẵn cho 4 tập (DBLP, CITE, ACM, AMAP) | nhóm tự pretrain |
| PUBMED, CORAFULL | bản huấn luyện theo batch 2.000 nút | toàn đồ thị, nên rất chậm (xem bên dưới) |
| Embedding để chấm | đầu ra khi huấn luyện (đầu vào có nhiễu) | embedding sạch, giữ hai view |
| Cách lấy điểm | epoch có ACC cao nhất (dùng nhãn) | điểm sau bước cuối; điểm ở epoch tốt nhất báo cáo riêng |
| Seed | "10 lần với seed khác nhau", không nêu seed | seed 0–9 |
| Baseline DFCN | số của bài lấy từ DFCN chạy theo cấu hình gốc của DFCN | DFCN chạy cùng lịch và learning rate với DCRN |
| Môi trường | PyTorch 1.8, RTX 3090 | PyTorch của Kaggle/Colab, T4 hoặc P100; GPU không hoàn toàn tất định |

Các lựa chọn ở những chỗ bài báo không nói rõ (Eq. 5 và 8, cách readout chia nhóm, nhiễu đặc trưng, cách bỏ cạnh, propagation loss) được mô tả trong `docs/formal.md` và `docs/dcrn.md`. Trên DBLP, đầu vào đã giống mã gốc (PCA-50) mà DCRN-A vẫn thấp hơn bài báo nhiều, nên khác biệt về PCA không giải thích được toàn bộ khoảng cách.

**PUBMED và CORAFULL không chạy mặc định.** Bài báo báo cáo Bảng 4 và Hình 5 trên 6 tập, nhưng tác giả huấn luyện hai tập này theo batch 2.000 nút, còn pipeline huấn luyện trên toàn đồ thị (khoảng 20.000 nút). Trên GPU Kaggle, một seed đo được khoảng 40 phút cho 4 mô hình trên PUBMED và khoảng 4,7 giờ trên CORAFULL, so với khoảng 20 phút cho cả DBLP, CITE, ACM, AMAP. Vì vậy notebook 02 và 03 mặc định chạy 4 tập (02 khoảng 3,5 giờ cho 10 seed) và bảng so sánh với bài báo chỉ gồm các tập đã chạy. Muốn chạy thêm, thêm `"pubmed"` hoặc `"corafull"` vào `datasets` ở phiên riêng; hai tập này chấm epoch tốt nhất mỗi `best_every_large` = 50 bước. Kết quả trên hai tập này vẫn khác cách tác giả huấn luyện."""

PARAMS = """STUDY = "__STUDY__"
mode = "formal"  # "formal": chạy thật | "smoke": kiểm tra nhanh 1 seed, 1 epoch | "review": đọc bảng lưu sẵn
datasets = __DATASETS__  # chọn trong: __ALLOWED__
first_seed = 0
last_seed = 9  # tính cả last_seed; bài báo chạy 10 lần (seed 0–9)
best_every = 10  # chấm thêm K-means mỗi best_every bước để báo cáo epoch tốt nhất
best_every_large = 50  # như trên, riêng PUBMED và CORAFULL
__EXTRA__
WANDB_API_KEY = "__KEY__"  # hoặc để trống và dùng Secret tên WANDB_API_KEY; đừng commit khi có key
WANDB_ENTITY = ""  # để trống: entity mặc định của pipeline
WANDB_PROJECT = ""  # để trống: dcrn-reproduction
sync_wandb = True  # formal: đưa từng run và bảng tổng hợp lên W&B (bắt buộc có key)
sync_summary_tables = True

repo_url = "https://github.com/eiwik1402/clustering.git"
branch = "feat/experiments"
resume_from = ""  # Kaggle: thư mục output của phiên trước, có chứa runs/
save_to_drive = True  # Colab: lưu kết quả vào MyDrive/DCRN"""

BOOT = """import os, subprocess, sys
from pathlib import Path

root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "scripts/notebook_kit.py").exists()), None)
if root is None:
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/content") if "google.colab" in sys.modules else Path.home() / "dcrn-experiments"
    root = base / "clustering"
    if (root / ".git").exists():
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1", "origin", branch], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "-B", branch, "FETCH_HEAD"], check=True)
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", "--depth", "1", "--branch", branch,
                        repo_url, str(root)], check=True)
os.chdir(root)
sys.path.insert(0, str(root))
from scripts.notebook_kit import Session

s = Session(STUDY, mode=os.environ.get("DCRN_MODE", mode), datasets=datasets, first_seed=first_seed,
            last_seed=last_seed, best_every=best_every,
            best_every_large=best_every_large, wandb_api_key=WANDB_API_KEY, wandb_entity=WANDB_ENTITY,
            wandb_project=WANDB_PROJECT, sync_wandb=sync_wandb, sync_summary_tables=sync_summary_tables,
            resume_from=resume_from, save_to_drive=save_to_drive__ATTR__)"""

AUTHORS_SECTION = """## 4. So sánh với mã gốc của tác giả
Chạy chính mã gốc của tác giả ([yueliu1999/DCRN, commit 189f6f3](https://github.com/yueliu1999/DCRN/tree/189f6f3)) trên các tập đã chọn, cùng seed, rồi đặt DCRN-A của nhóm cạnh bài báo và mã gốc. Mã gốc giữ nguyên: PCA (DBLP 50 chiều; CITE, ACM, AMAP 100 chiều), chuẩn hoá đồ thị theo hàng, trọng số pretrain tác giả phát hành (một bộ dùng cho mọi seed), siêu tham số trong `utils.setup`, 400 epoch, K-means 20 lần khởi tạo sau mỗi epoch. Notebook chỉ bọc hàm `clustering` để ghi điểm từng epoch, nên một lần chạy cho cả điểm theo cách tác giả báo cáo (*tốt nhất*: epoch có ACC cao nhất) và điểm sau epoch cuối (*cuối*, như điểm chính thức của nhóm). `Δ%` là độ lệch tương đối so với bài báo.

Cách đọc: nếu mã gốc *tốt nhất* gần bài báo thì số của bài báo tái hiện được bằng mã gốc, và phần nhóm thấp hơn đến từ những chỗ pipeline khác mã gốc (bảng *Khác với bài báo và mã gốc* ở đầu notebook). Khoảng cách giữa *tốt nhất* và *cuối* của mã gốc cho biết cách chọn epoch đóng góp bao nhiêu.

Giới hạn: tác giả chỉ phát hành trọng số pretrain cho DBLP, CITE, ACM, AMAP nên chỉ chạy các tập này; thư viện là bản có sẵn của Kaggle (PyTorch 2.x), không phải PyTorch 1.8 của tác giả. Thời gian thêm khoảng 3–5 phút mỗi seed mỗi tập (chủ yếu là K-means sau mỗi epoch), tức khoảng 2–3,5 giờ cho 4 tập × 10 seed; kết quả lưu ở `authors/` trong output nên `resume_from` dùng lại được. Ở chế độ formal có W&B, mỗi lần chạy mã gốc được đưa lên cùng project, group `authors`, tên `<tập>-authors-<seed>` (ACC theo epoch; điểm tốt nhất và cuối ở summary). Muốn bỏ phần này: `with_authors = False`."""

# Bảng 4 và Hình 5 có 6 tập; mặc định chạy 4 tập, PUBMED và CORAFULL thêm vào khi cần (xem DIFFERENCES).
ABLATION = ["dblp", "cite", "acm", "amap"]

NOTEBOOKS = {
    "02_ablation_table4.ipynb": dict(
        study="paper", datasets=ABLATION, authors=True,
        title="""# Thực nghiệm 2: Ablation DICR và Propagated Regularization (Bảng 4)

Đo đóng góp của **D** (Dual Information Correlation Reduction, $\\mathcal L_N + \\mathcal L_F$) và **P** (propagated regularization, $\\gamma\\mathcal L_R$).

| Pipeline | Bảng 4 | $\\gamma\\mathcal L_R$ | $\\mathcal L_N + \\mathcal L_F$ | View |
|---|---|---|---|---|
| DFCN | Baseline | | | một view |
| Baseline-P | Baseline-P | ✓ | | một view |
| Baseline-D | Baseline-D | | ✓ | hai view bị biến dạng |
| DCRN-A | Baseline-P-D | ✓ | ✓ | hai view bị biến dạng |""",
        notes="""Gợi ý: thứ tự ACC trong bài là Baseline < Baseline-P < Baseline-D ≤ Baseline-P-D trên mọi tập; đối chiếu bảng mức tăng ở trên. `docs/formal.md` (mục *Where the DBLP gap appears*) đã phân tích phần thiếu hụt của DCRN-A trên DBLP. Nguồn sai lệch còn mở: chi tiết backbone DFCN, cách hiểu Eq. 5 và 8, cách chia nhóm của readout, pretrain tự làm, tính không tất định trên GPU.""",
    ),
    "03_ablation_fig5.ipynb": dict(
        study="dual", datasets=ABLATION,
        title="""# Thực nghiệm 3: Giảm tương quan mức mẫu và mức đặc trưng (Hình 5)

Tách hai nhánh của DICR: **S** (mức mẫu, $\\mathcal L_N$) và **F** (mức đặc trưng, $\\mathcal L_F$). Không biến thể nào dùng $\\mathcal L_R$.

| Pipeline | Hình 5 | $\\mathcal L_N$ | $\\mathcal L_F$ |
|---|---|---|---|
| DFCN | Baseline | | |
| Baseline-F | Baseline-F | | ✓ |
| Baseline-S | Baseline-S | ✓ | |
| Baseline-D | Baseline-F-S | ✓ | ✓ |

Hình 5 không in số liệu. Giá trị để so: Baseline và Baseline-F-S lấy từ Bảng 4; Baseline-S chỉ có ACC trên DBLP ≈ 76.00 + 3.60 (văn bản ghi "3.60% accuracy improvement", giả định là điểm %); Baseline-F không có số.""",
        notes="""Gợi ý: so độ lớn đóng góp của $\\mathcal L_N$ và $\\mathcal L_F$ và đối chiếu bảng nhận định ở trên; liên hệ với cách chia nhóm của readout $\\mathcal R$ (bài báo không mô tả rõ, xem `docs/dcrn.md`).""",
    ),
    "04_custom_ablation.ipynb": dict(
        study="custom", datasets=["dblp", "acm"],
        title="""# Thực nghiệm 4: Bỏ cạnh theo độ tương đồng hay ngẫu nhiên (ablation tự thiết kế)

Graph Distortion Module bỏ 10% cạnh có hai đầu mút ít tương đồng nhất (Eq. 2). Tiêu chí này có quan trọng không, hay bỏ ngẫu nhiên 10% cạnh cũng đủ? **DCRN-A** bỏ theo độ tương đồng như bài báo; **Random-10** bỏ ngẫu nhiên cùng số cạnh. Phần còn lại giữ nguyên, hai mô hình dùng chung checkpoint trong từng seed. Dữ liệu: DBLP (thưa, 3.528 cạnh) và ACM (dày hơn, 13.128 cạnh). Bài báo không thử bỏ ngẫu nhiên, nên chỉ DCRN-A có giá trị để so.""",
        notes="""Gợi ý: nếu bỏ ngẫu nhiên ngang bỏ theo độ tương đồng, lợi ích của $A^m$ đến từ bản thân việc nhiễu cấu trúc chứ không phải từ tiêu chí. Liên hệ với mật độ đồ thị và số nút bị cô lập sau khi bỏ cạnh (`docs/formal.md`, mục *What the edge ablation measures*).""",
    ),
    "05_new_dataset.ipynb": dict(
        study="wiki", datasets=["wiki"], attributes=True,
        title="""# Thực nghiệm 5: Tập dữ liệu mới Wiki

Wiki (2.405 nút, 4.973 đặc trưng, 11.596 cạnh, 17 lớp) không có trong bài báo. Dùng lại cấu hình của DBLP (lr 1e-4, α = 0.2), thuộc tính gốc và K = 17, không tinh chỉnh. So DCRN-A với DFCN và với K-means trên thuộc tính gốc. Các lớp không cân bằng, nên đọc macro F1 cùng với ACC, NMI, ARI.""",
        notes="""Gợi ý: DCRN-A có vượt DFCN và K-means không; so ACC với macro F1 vì lớp không cân bằng; với 17 cụm readout chia nhóm khoảng 140 nút, $\\mathcal L_F$ còn mang thông tin không; learning rate chưa tinh chỉnh làm hạn chế kết luận. Trích kết quả đã công bố của các phương pháp khác trên Wiki làm mốc tham chiếu, kèm nguồn.""",
    ),
}


def md(text):
    """Return a markdown cell.

    Args:
        text: Cell source.

    Returns:
        Notebook cell dict.
    """
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    """Return an empty-output code cell.

    Args:
        text: Cell source.

    Returns:
        Notebook cell dict.
    """
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def build(spec, key=""):
    """Build one Kaggle notebook from its spec.

    Args:
        spec: Entry of NOTEBOOKS (study, datasets, title, notes).
        key: W&B key written into the settings cell; empty by default.

    Returns:
        Notebook dict in nbformat 4.
    """
    from scripts.formal import STUDIES

    allowed = STUDIES[spec["study"]][0]
    attributes, authors = spec.get("attributes"), spec.get("authors")
    extra = ("run_attributes = False  # formal: thêm đối chứng K-means trên thuộc tính gốc (10 seed, CPU)\n"
             if attributes else "")
    extra += ("with_authors = True  # chạy thêm mã gốc của tác giả để so (mục 4)\n" if authors else "")
    params = (PARAMS.replace("__STUDY__", spec["study"]).replace("__DATASETS__", repr(spec["datasets"]))
              .replace("__ALLOWED__", ", ".join(allowed)).replace("__KEY__", key).replace("__EXTRA__", extra))
    boot = BOOT.replace("__ATTR__", ",\n            run_attributes=run_attributes" if attributes
                        else ",\n            with_authors=with_authors" if authors else "")
    cells = [
        md(spec["title"] + "\n\n" + HOW_TO),
        md(DIFFERENCES),
        md("## Thiết lập\nChỉ cần sửa ô này."),
        code(params),
        code(boot),
        md("## 1. Huấn luyện\nMỗi mô hình chạy xong in một dòng: điểm chính thức và điểm ở epoch tốt nhất. Mô hình đã có kết quả được bỏ qua; log đầy đủ ở `out/logs/`."),
        code("s.train()"),
        md("## 2. Kết quả cuối\nĐiểm chính thức sau bước fine-tune cuối: trung bình ± độ lệch chuẩn (%) qua các seed, `n` là số seed; kèm độ đo không cần nhãn."),
        code("s.show_final()"),
        md("## 3. So sánh với bài báo\nChênh lệch = nhóm − bài báo (điểm %); độ lệch tương đối = chênh lệch / bài báo × 100; đọc kèm cột `n`. Sau đó là điểm ở epoch tốt nhất (lạc quan, như mã gốc của tác giả) cạnh điểm chính thức và so với bài báo."),
        code("s.show_paper()"),
        *([md(AUTHORS_SECTION), code("s.train_authors()\ns.show_authors()")] if authors else []),
        md(f"## {4 + bool(authors)}. Phân tích sơ bộ\nThay đổi theo cặp trong cùng seed (cùng checkpoint), `thắng (ACC)` là số seed model có ACC cao hơn reference; ACC trung bình theo bước fine-tune."),
        code("s.show_analysis()"),
        md("### Nhận xét\nĐiền sau khi có kết quả. " + spec["notes"]),
        md(f"## {5 + bool(authors)}. Đưa bảng tổng hợp lên W&B"),
        code("s.sync_tables()"),
    ]
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def write(folder, key=""):
    """Write every notebook of NOTEBOOKS into a folder.

    Args:
        folder: Destination folder.
        key: W&B key for the settings cell; empty by default.

    Returns:
        None.
    """
    folder.mkdir(parents=True, exist_ok=True)
    books = {name: build(spec, key) for name, spec in NOTEBOOKS.items()}
    for name, book in books.items():
        text = json.dumps(book, ensure_ascii=False, indent=1) + "\n"
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    print("Đã ghi", len(books), "notebook vào", folder)


def main():
    """Write the notebooks into notebooks/kaggle, or key-filled copies elsewhere.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-key-dir", type=Path, help="thêm một bản có điền WANDB_API_KEY (lấy từ biến môi trường)")
    args = parser.parse_args()
    write(OUT)
    if args.with_key_dir:
        key = os.environ.get("WANDB_API_KEY", "").strip()
        if not key:
            raise SystemExit("Đặt biến môi trường WANDB_API_KEY trước.")
        write(args.with_key_dir, key)


if __name__ == "__main__":
    main()
