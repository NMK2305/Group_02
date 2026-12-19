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

HOW_TO = """**Cách chạy trên Kaggle.** *File → Import Notebook* để tải notebook lên; trong *Settings* bật **Internet** và chọn **GPU**; thêm Secret `WANDB_API_KEY` (*Add-ons → Secrets*) hoặc điền vào ô thiết lập; rồi *Run All*. Notebook tự `git clone` nhánh `feat/experiments`, kiểm tra mã băm của `src/`, tải dữ liệu và ghi kết quả vào `/kaggle/working/dcrn/aligned-v1/`. Chạy tiếp ở phiên sau: *Save Version*, gắn output đó làm input và đặt `resume_from`. Trên Colab cũng chạy được; kết quả lưu ở `MyDrive/DCRN/`.

**Như bài báo.** Mỗi mô hình chạy 10 lần (seed 0–9), báo cáo trung bình ± độ lệch chuẩn. Mỗi tập pretrain một lần (như mã gốc), mọi mô hình và seed dùng chung checkpoint đó; seed quyết định tâm K-means ban đầu, nhiễu đặc trưng và K-means khi chấm. Mô hình đã chạy ở notebook khác được dùng lại.

**Độ đo.** Có nhãn thật: ACC (ghép Hungarian), NMI, ARI, kèm macro F1 như bài báo. Không cần nhãn, trên embedding cuối: Silhouette, Davies–Bouldin, Calinski–Harabasz. Điểm *chính thức* là K-means sau epoch fine-tune thứ 400, như bài báo. Điểm ở *epoch tốt nhất* (chấm mỗi `best_every` epoch, PUBMED và CORAFULL mỗi `best_every_large` epoch, giữ mốc có ACC cao nhất, như mã gốc của tác giả) dùng nhãn để chọn nên lạc quan, chỉ để so với bài báo.

Code nằm ở `scripts/best_epoch.py` (cài DCRN) và `scripts/notebook_kit.py` (chạy, bảng, biểu đồ). Notebook 01 dùng pipeline frozen riêng và không bị ảnh hưởng."""

DIFFERENCES = """## Cách cài đặt: theo bài báo, chỗ bài báo im lặng theo mã gốc
Nhóm tự cài DCRN dựa trên mô tả của `paper/DCRN.pdf`. Ở những chỗ bài báo không nói rõ, nhóm tham khảo mã gốc của tác giả ([yueliu1999/DCRN, commit 189f6f3](https://github.com/yueliu1999/DCRN/tree/189f6f3) và mã pretrain đi kèm trong README) rồi tự viết lại. Cột *Nguồn*: **BB** = bài báo nêu rõ, **MG** = bài báo không nói, theo mã gốc.

| Điểm | Cài đặt | Nguồn |
|---|---|---|
| Thuộc tính đầu vào | PCA 50 chiều (DBLP), 100 chiều (các tập khác, cả Wiki) | MG |
| Ã | D⁻¹(A + I), chuẩn hoá theo hàng; dùng cho IGAE, mục tiêu tái tạo và L_R | BB |
| Pretrain AE | 100 epoch, batch 256, lr 1e-3, loss 10·MSE(X̂, X) | MG |
| Pretrain IGAE | 50 epoch, toàn đồ thị, trên A thô như mã gốc, MSE(Ẑ, AX) + 0.1·MSE(Â, A) | MG |
| Pretrain chung | 100 epoch; MSE(X̂, X) + 0.1·MSE(Ẑ, ÃX) + 0.01·MSE(Â, Ã) + 0.1·MSE(Z_AE, Z_IGAE) | BB (số epoch), MG (hệ số) |
| Seed của pretrain | pretrain một lần mỗi tập (seed 1), seed 0–9 chỉ dùng cho fine-tune | MG |
| Nhiễu đặc trưng | X ⊙ N, N ~ N(1, 0.1), hai lần rút độc lập mỗi epoch | BB |
| Bỏ cạnh | cosine trên embedding IGAE sạch; mỗi nút bỏ liên kết tới round(0.1·N) nút ít tương đồng nhất (xem ghi chú dưới bảng) | BB (cosine), MG (cách chọn) |
| Aᵐ | D^-½(A ⊙ M + I)D^-½ | BB |
| Aᵈ | PPR trên D^-½(A + I)D^-½, α = 0.2 (0.1 với PUBMED) | BB |
| Hai view | (X̃, Aᵐ) và (X̃, Aᵈ), cùng một encoder; Z = ½(Z^v1 + Z^v2) | BB |
| L_N, L_F | trên embedding của từng view; trung bình (S_ii − 1)² + trung bình S_ij² ngoài đường chéo | BB (đối tượng), MG (hệ số) |
| Readout | K khối nút liên tiếp, khối cuối nhận phần dư; K = số cụm | BB (K), MG (cách chia) |
| L_R | JSD(Z, ÃZ) trên Z hợp nhất | BB |
| Decoder khi fine-tune | chạy trên Aᵈ | MG |
| L_REC, L_KL | MSE(X̂, X) + MSE(Ẑ, ÃX) + 0.1·MSE(Â, Ã); KL kiểu DFCN | BB (theo DFCN), MG (hệ số 0.1) |
| Tổng loss, lịch | L_N + L_F + γL_R + L_REC + λL_KL; γ = 1e3, λ = 10; Adam; 400 epoch; lr 1e-3 AMAP, 1e-4 DBLP, 5e-5 ACM, 1e-5 CITE/PUBMED/CORAFULL | BB |
| Điểm chính thức | K-means (20 lần khởi tạo) trên Z của lượt huấn luyện thứ 400 | BB (thời điểm), MG (embedding) |
| Điểm "tốt nhất" | epoch có ACC cao nhất, báo cáo riêng | MG |

**Ghi chú về bỏ cạnh.** Cách chọn của mã gốc xét 10% *số nút* ít tương đồng nhất với mỗi nút, mà hàng xóm của một nút hầu như không rơi vào nhóm đó. Sau khi pretrain đủ lịch (seed 0, CPU), cách này bỏ 0/7.056 liên kết trên DBLP, 0/9.104 trên CITE, 1/26.256 trên ACM và 10/238.162 trên AMAP, nên Aᵐ gần như trùng Ã đối xứng và view thứ nhất chỉ khác view gốc ở nhiễu đặc trưng. Bài báo viết "the lowest 10% linkage relation would be manually removed", có thể hiểu là bỏ 10% số cạnh; nhóm giữ cách của mã gốc. Số liên kết thực sự bị bỏ ghi ở trường `links_removed` trong file kết quả của từng mô hình.

**Còn khác mã gốc** (bài báo nêu rõ nên theo bài báo): mã gốc chuẩn hoá Aᵐ theo hàng, tính L_N và L_F riêng cho nhánh AE và IGAE với trọng số theo tập, tính L_R trên các lớp IGAE, và do thứ tự tham số khi gọi hàm, view đầu tiên thực ra dùng Aᵈ. Ngoài ra mã gốc chạy PyTorch 1.8 trên RTX 3090, dùng trọng số pretrain có sẵn và chọn epoch tốt nhất bằng nhãn. Mã gốc chạy lại trong notebook 02 (mục 4) để so trực tiếp.

**PUBMED và CORAFULL không chạy mặc định.** Tác giả huấn luyện hai tập này theo batch 2.000 nút; bản của nhóm chạy trên toàn đồ thị (khoảng 20.000 nút), nên rất chậm và tốn bộ nhớ. Notebook 02 và 03 mặc định chạy 4 tập; muốn chạy thêm, thêm `"pubmed"` hoặc `"corafull"` vào `datasets` ở phiên riêng."""

VIEW_SECTION = """## 5. Kiểm chứng: DCRN-A với L_R theo từng view
Ở lần chạy đầy đủ, DCRN-A (P + D) sụp trên DBLP và AMAP: ACC đạt đỉnh ở khoảng epoch 10–20 rồi tụt đến epoch 400, trong khi Baseline-P và Baseline-D đều ổn. Giả thuyết: theo bài báo, nhóm tính $\\mathcal L_R = JSD(Z, \\tilde A Z)$ trên Z hợp nhất với Ã gốc, trong khi hai view được mã hoá trên $A^m$ và $A^d$ và decoder chạy trên $A^d$; với γ = 1000, L_R kéo Z ngược về Ã và làm sụp embedding. Mã gốc tính L_R theo từng view, trên đồ thị của chính view đó.

**DCRN-A-V** giống hệt DCRN-A của cùng seed (cùng checkpoint, tâm cụm, nhiễu, lịch), chỉ khác $\\mathcal L_R = \\tfrac12[JSD(Z^{v1}, A^m Z^{v1}) + JSD(Z^{v2}, A^d Z^{v2})]$. Chỉ chạy DBLP và AMAP, seed 0–2 (khoảng 10–20 phút trên T4). Nên gắn output của lần chạy 02 trước làm `resume_from` để dùng lại checkpoint pretrain và kết quả DCRN-A; các mục trên khi đó chỉ đọc lại kết quả. Nếu DCRN-A-V không còn sụp, giả thuyết được ủng hộ."""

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
        notes="""Gợi ý: thứ tự ACC trong bài là Baseline < Baseline-P < Baseline-D ≤ Baseline-P-D trên mọi tập; đối chiếu bảng mức tăng ở trên. So thêm với mã gốc ở mục 4. Nguồn sai lệch còn mở: những chỗ nhóm theo bài báo mà mã gốc làm khác (bảng *Cách cài đặt*), pretrain tự làm, phiên bản thư viện và tính không tất định trên GPU.""",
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
        notes="""Gợi ý: so độ lớn đóng góp của $\\mathcal L_N$ và $\\mathcal L_F$ và đối chiếu bảng nhận định ở trên; liên hệ với cách chia nhóm của readout $\\mathcal R$ (bài báo không mô tả rõ; nhóm theo mã gốc, xem bảng *Cách cài đặt*).""",
    ),
    "04_custom_ablation.ipynb": dict(
        study="custom", datasets=["dblp", "acm"],
        title="""# Thực nghiệm 4: Bỏ cạnh theo độ tương đồng hay ngẫu nhiên (ablation tự thiết kế)

Graph Distortion Module bỏ các liên kết ít tương đồng nhất theo cosine (Eq. 2). Tiêu chí cosine có quan trọng không, hay bỏ ngẫu nhiên cũng đủ, và bỏ cạnh có giúp gì so với không bỏ? Bài báo không thử bỏ ngẫu nhiên. Mọi mô hình dưới đây là DCRN-A đầy đủ, chỉ khác cách tạo Aᵐ; trong từng seed chúng dùng chung checkpoint pretrain, tâm cụm ban đầu và lịch huấn luyện. Dữ liệu: DBLP (thưa, 3.528 cạnh) và ACM (dày hơn, 13.128 cạnh).

| Mô hình | Cách bỏ cạnh |
|---|---|
| **DCRN-A** | như mã gốc: với mỗi nút, bỏ liên kết tới 10% *số nút* ít tương đồng nhất |
| **Random-10** | bỏ ngẫu nhiên đúng số liên kết của DCRN-A |
| **Edge-10** | bỏ 10% *số cạnh đang có* có cosine thấp nhất giữa hai đầu mút (cách hiểu thứ hai của câu "the lowest 10% linkage relation would be manually removed") |
| **Random-E10** | bỏ ngẫu nhiên đúng số cạnh của Edge-10 |

**Vì sao có hai cặp.** Cách của mã gốc gần như không bỏ liên kết nào (DBLP 0/7.056, ACM 1/26.256; xem mục *Cách cài đặt*), nên DCRN-A và Random-10 trùng nhau và cặp này không trả lời được câu hỏi. Cặp Edge-10 / Random-E10 thực sự bỏ khoảng 10% cạnh (DBLP khoảng 353, ACM khoảng 1.313 cạnh), nên mới so được tiêu chí cosine với ngẫu nhiên. So Edge-10 và Random-E10 với DCRN-A cho biết bỏ cạnh thật sự giúp hay hại so với gần như không bỏ. Số liên kết thực sự bị bỏ in ở mục 4 (trường `links_removed`).""",
        notes="""Gợi ý: (1) Random-E10 − Edge-10: nếu xấp xỉ 0, tiêu chí cosine không quan trọng, lợi ích (nếu có) đến từ bản thân việc nhiễu cấu trúc. (2) Edge-10 − DCRN-A: bỏ cạnh thật sự giúp hay hại; lưu ý DCRN-A sụp trên DBLP vì cách đặt L_R (notebook 02), nên so cả điểm cuối lẫn đường ACC theo epoch. (3) So DBLP (thưa) với ACM (dày): bỏ 10% cạnh trên đồ thị thưa dễ làm rời nút hơn. (4) DCRN-A − Random-10 xấp xỉ 0 là do gần như không có cạnh nào bị bỏ, không phải kết luận về phương pháp.""",
    ),
    "05_new_dataset.ipynb": dict(
        study="wiki", datasets=["wiki"], attributes=True,
        title="""# Thực nghiệm 5: Tập dữ liệu mới Wiki

Wiki (2.405 nút, 4.973 đặc trưng, 11.596 cạnh, 17 lớp) không có trong bài báo. Dùng lại cấu hình của DBLP (lr 1e-4, α = 0.2), PCA 100 chiều như các tập khác và K = 17, không tinh chỉnh. So DCRN-A với DFCN và với K-means trên thuộc tính gốc. Các lớp không cân bằng, nên đọc macro F1 cùng với ACC, NMI, ARI.""",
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
        *([md(AUTHORS_SECTION), code("s.train_authors()\ns.show_authors()"),
           md(VIEW_SECTION), code('s.train_view(datasets=["dblp", "amap"], seeds=[0, 1, 2])\ns.show_view()')]
          if authors else []),
        md(f"## {4 + 2 * bool(authors)}. Phân tích sơ bộ\nThay đổi theo cặp trong cùng seed (cùng checkpoint), `thắng (ACC)` là số seed model có ACC cao hơn reference; ACC trung bình theo bước fine-tune."),
        code("s.show_analysis()"),
        md("### Nhận xét\nĐiền sau khi có kết quả. " + spec["notes"]),
        md(f"## {5 + 2 * bool(authors)}. Đưa bảng tổng hợp lên W&B"),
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
