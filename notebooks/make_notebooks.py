"""Sinh các notebook Colab cho thực nghiệm ablation.

Chạy từ thư mục gốc của repo: python notebooks/make_notebooks.py
Sửa file này, không sửa trực tiếp các file .ipynb được sinh ra.
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

SETUP_MD = """## Thiết lập (Google Colab)
1. Đặt repo trên Google Drive tại `MyDrive/clustering`, bằng cách upload thư mục hoặc để ô bên dưới tự `git clone`.
2. Chọn **Runtime → Change runtime type → GPU**, rồi **Runtime → Run all**.

Dữ liệu được tự tải về `data/` ở lần dùng đầu tiên. Mỗi lần chạy xong được lưu vào `results/runs/<dataset>.json`, trọng số pretrain lưu ở `checkpoints/`, tất cả nằm trên Drive. Nếu Colab bị ngắt kết nối, chạy lại notebook sẽ tiếp tục từ chỗ dừng. Các notebook dùng chung cache, nên một biến thể đã chạy ở notebook này sẽ được dùng lại ở notebook khác.

Đặt `SMOKE_TEST = True` để kiểm tra toàn bộ notebook trong vài phút (1 seed, 20 epoch). Kết quả chạy thử được lưu dưới khoá riêng, không lẫn với kết quả thật."""

SETUP_CODE = """import os, sys, subprocess
REPO_DIR = '/content/drive/MyDrive/clustering'
REPO_URL = 'https://github.com/eiwik1402/clustering.git'
try:
    from google.colab import drive
    drive.mount('/content/drive')
    if not os.path.exists(REPO_DIR):
        subprocess.run(['git', 'clone', REPO_URL, REPO_DIR], check=True)
except ImportError:  # chạy trên máy cá nhân
    REPO_DIR = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

import torch, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from src import utils as report
from src.model import DEVICE
from src.metrics import summarize
from src.utils import PAPER_DATASETS, SEEDS, TABLE4_VARIANTS, FIG5_VARIANTS, run_variants
print('torch', torch.__version__, '| thiết bị:', DEVICE)

SMOKE_TEST = False  # True: chạy thử nhanh (1 seed, 20 epoch)
SMOKE = dict(n_seeds=1, epochs=20) if SMOKE_TEST else {}"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def save(name, cells):
    notebook = {
        "cells": [cells[0], md(SETUP_MD), code(SETUP_CODE), *cells[1:]],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    (OUT / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


DISCREPANCY_MD = """## Phân tích sai lệch
Điền sau khi có kết quả. Các nguyên nhân khả dĩ cần đối chiếu với số liệu ở trên:

1. **Chi tiết backbone.** Bài DCRN dựa vào DFCN mà không mô tả lại. AE (128-256-512-20), IGAE (128-256-20), phép trộn $Z = \\beta Z_g + Z_l$, hàm kích hoạt tanh/LeakyReLU và trọng số tái tạo cấu trúc 0.1 được cài theo mô tả của DFCN, nhưng các chi tiết không được nêu có thể khác.
2. **Siêu tham số không nêu rõ.** Số 0.1 trong $\\mathcal N(1, 0.1)$ là độ lệch chuẩn hay phương sai; nhiễu lấy một lần hay mỗi epoch (`resample_noise`); embedding dùng để bỏ cạnh theo độ tương đồng; cách hàm readout $\\mathcal R$ chia nhóm nút; learning rate và batch size khi pretrain.
3. **DICR áp dụng lên đâu.** Eq. 4 và 7 chỉ dùng $Z^{v_1}, Z^{v_2}$; nhóm làm đúng theo công thức.
4. **Trọng số pretrain.** Nhóm tự pretrain thay vì dùng checkpoint của tác giả.
5. **Cách báo cáo.** Bài báo không nói lấy kết quả ở epoch nào. So bảng *final* (cách của nhóm) với bảng *best epoch* (chọn epoch bằng nhãn).
6. **Đồ thị lớn.** Trên PUBMED và CORAFULL, nhóm tính $\\mathcal L_N$ và phần tái tạo cấu trúc trên 4096 nút ngẫu nhiên mỗi epoch, và chạy ít seed hơn.
7. **Ngẫu nhiên và phần mềm.** Bài báo dùng PyTorch 1.8 trên RTX 3090, nhóm dùng môi trường Colab hiện tại; các phép tính trên GPU không hoàn toàn tất định."""

# ---------------------------------------------------------------- 02
save("02_paper_ablation.ipynb", [
    md("""# 02 — Ablation DICR và Propagated Regularization (Bảng 4 bài báo)

**Mục tiêu.** Đo đóng góp của hai thành phần chính của DCRN trên cả sáu tập dữ liệu:
- **D**: Dual Information Correlation Reduction, $\\mathcal L_N + \\mathcal L_F$ (Eq. 5, 8);
- **P**: propagated regularization, $\\gamma\\mathcal L_R = \\gamma\\,JSD(Z, \\tilde A Z)$ (Eq. 10).

| Biến thể | $\\mathcal L_{REC} + \\lambda\\mathcal L_{KL}$ | $\\gamma\\mathcal L_R$ | $\\mathcal L_N + \\mathcal L_F$ | View |
|---|---|---|---|---|
| Baseline (DFCN) | ✓ | | | một view, $(X, \\hat A)$ |
| Baseline-P | ✓ | ✓ | | một view |
| Baseline-D | ✓ | | ✓ | hai view bị biến dạng |
| Baseline-P-D (DCRN) | ✓ | ✓ | ✓ | hai view bị biến dạng |

Baseline của bài báo là DFCN, mã hoá đồ thị gốc một lần. DICR cần hai view nên các biến thể -D dùng Graph Distortion Module.

**Cấu hình** (theo phần *Parameters Setting*): Adam; lr 1e-3 cho AMAP, 1e-4 cho DBLP, 5e-5 cho ACM, 1e-5 cho CITE/PUBMED/CORAFULL; α = 0.2 (0.1 cho PUBMED); λ = 10; γ = 1e3; K = C; 400 epoch sau pretrain (AE và IGAE mỗi mạng 30 epoch, rồi ghép chung 100 epoch). Kết quả là K-means trên $Z$ sau epoch cuối, lấy trung bình qua các seed. Các biến thể trong cùng một seed dùng chung trọng số pretrain."""),
    md("## 1. Chạy mọi biến thể trên mọi tập dữ liệu\nCác đồ thị lớn chạy lâu nhất; có thể sắp lại `DATASETS` để chạy các tập nhỏ trước."),
    code("""DATASETS = list(PAPER_DATASETS)
display(pd.DataFrame({'số seed': SEEDS}).T[DATASETS])
results = {ds: run_variants(ds, TABLE4_VARIANTS, **SMOKE) for ds in DATASETS}"""),
    md("## 2. Kết quả của nhóm theo bố cục Bảng 4"),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))"""),
    md("## 3. So sánh với bài báo và độ lệch tương đối\nĐộ lệch tương đối = (nhóm − bài báo) / bài báo × 100."),
    code("""cmp = pd.concat({ds: report.comparison_table(res, report.PAPER_TABLE4[ds]) for ds, res in results.items()})
display(cmp)"""),
    md("""### 3.1 Báo cáo theo epoch tốt nhất (chỉ để thảo luận)
Nhiều mã nguồn phân cụm đồ thị báo cáo epoch có ACC cao nhất, tức là dùng nhãn để chọn epoch. Bảng này cho biết cách báo cáo đó giải thích được bao nhiêu phần chênh lệch. Đây không phải kết quả hợp lệ cho bài toán không giám sát."""),
    code("""display(pd.concat({ds: report.comparison_table(res, report.PAPER_TABLE4[ds], 'best') for ds, res in results.items()}))"""),
    md("## 4. Mức tăng so với Baseline (điểm %)\nBài báo báo cáo P tăng 0.5–1.0 và D tăng 3.63 ACC trên DBLP."),
    code("""gain = {}
for ds, res in results.items():
    base = summarize(res['Baseline'])
    gain[ds] = pd.DataFrame({v: {m: summarize(r)[m][0] - base[m][0] for m in base} for v, r in res.items() if v != 'Baseline'})
display(pd.concat(gain).round(2))"""),
    md("## 5. Biểu đồ"),
    code("""for ds, res in results.items():
    report.bar_chart(res, f'Ablation Bảng 4 — {ds.upper()}'); plt.show()
report.curve_chart(results['dblp'], 'ACC', 'DBLP — ACC theo epoch'); plt.show()"""),
    md(DISCREPANCY_MD),
])

# ---------------------------------------------------------------- 03
save("03_dual_reduction.ipynb", [
    md("""# 03 — Giảm tương quan mức mẫu và mức đặc trưng (Hình 5 bài báo)

**Mục tiêu.** Tách riêng hai nhánh của DICR:
- **S**: giảm tương quan mức mẫu $\\mathcal L_N = \\frac{1}{N^2}\\sum(S^{\\mathcal N} - I)^2$ với $S^{\\mathcal N}_{ij} = \\cos(Z^{v_1}_i, Z^{v_2}_j)$;
- **F**: giảm tương quan mức đặc trưng $\\mathcal L_F = \\frac{1}{d^2}\\sum(S^{\\mathcal F} - I)^2$ trên readout $\\tilde Z^{v_k} = \\mathcal R((Z^{v_k})^T) \\in \\mathbb R^{d \\times K}$.

Các biến thể: Baseline, Baseline-F, Baseline-S và Baseline-F-S (= Baseline-D của notebook 02, lấy lại từ cache). Như trong bài, không biến thể nào dùng $\\mathcal L_R$.

Hình 5 không in số liệu. Phần văn bản của bài nêu: Baseline-F kém hơn Baseline trên DBLP và CORAFULL, Baseline-S tốt hơn Baseline trên mọi tập (+3.60 ACC trên DBLP), và Baseline-F-S tốt nhất. Nhóm so sánh các xu hướng này và các giá trị lấy được từ Bảng 4."""),
    md("## 1. Chạy"),
    code("""DATASETS = list(PAPER_DATASETS)
results = {ds: run_variants(ds, FIG5_VARIANTS, **SMOKE) for ds in DATASETS}"""),
    md("## 2. Kết quả và so sánh"),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))
display(pd.concat({ds: report.comparison_table(res, report.PAPER_FIG5[ds]) for ds, res in results.items()}))"""),
    code("""for ds, res in results.items():
    report.bar_chart(res, f'Ablation Hình 5 — {ds.upper()}'); plt.show()"""),
    md("""## 3. Kiểm tra các nhận định định tính của bài báo
Mỗi ô là True khi ACC trung bình của nhóm khớp với nhận định."""),
    code("""acc = lambda res, v: summarize(res[v])['ACC'][0]
claims = pd.DataFrame({ds: {
    'S > Baseline': acc(r, 'Baseline-S') > acc(r, 'Baseline'),
    'F-S ≥ S': acc(r, 'Baseline-F-S') >= acc(r, 'Baseline-S'),
    'F-S ≥ F': acc(r, 'Baseline-F-S') >= acc(r, 'Baseline-F'),
    'F < Baseline (bài báo: chỉ DBLP, CORAFULL)': acc(r, 'Baseline-F') < acc(r, 'Baseline'),
} for ds, r in results.items()})
display(claims)"""),
    md(DISCREPANCY_MD + """
8. **Readout.** Bài báo không mô tả rõ $\\mathcal R$. Nhóm lấy trung bình trên các nhóm ngẫu nhiên cố định, mỗi nhóm khoảng N/K nút (theo Hình 3), nên $\\mathcal L_F$ phụ thuộc vào cách chia này. Đây là nguyên nhân cần xem trước tiên nếu Baseline-F lệch xa bài báo."""),
])

# ---------------------------------------------------------------- 08
save("08_custom_ablation.ipynb", [
    md("""# 08 — Ablation tự thiết kế: bỏ cạnh theo độ tương đồng hay ngẫu nhiên

**Câu hỏi (bài báo không nghiên cứu).** Graph Distortion Module tạo $A^m$ bằng cách bỏ 10% cạnh có hai đầu mút ít tương đồng nhất trong không gian ẩn (Eq. 2). Tiêu chí độ tương đồng này có quan trọng không, hay bỏ ngẫu nhiên 10% cạnh cũng đủ?

| Biến thể | Cách bỏ cạnh để tạo $A^m$ |
|---|---|
| DCRN (similarity) | cosine similarity thấp nhất trên embedding sau pretrain, như bài báo |
| DCRN (random) | cạnh ngẫu nhiên đều, cùng số lượng |
| DCRN (no removal) | $A^m = \\hat A$ (tỉ lệ 0), thêm làm đối chứng |

Các phần còn lại giữ nguyên như DCRN đầy đủ (Baseline-P-D). Dữ liệu: DBLP và ACM. DBLP thưa (3.528 cạnh) còn ACM dày hơn (13.128 cạnh), nên việc bỏ cạnh ảnh hưởng khác nhau trên mỗi tập."""),
    md("## 1. Chạy"),
    code("""FULL = TABLE4_VARIANTS['Baseline-P-D']
VARIANTS = {
    'DCRN (similarity)': FULL,
    'DCRN (random)': dict(FULL, edge_mode='random'),
    'DCRN (no removal)': dict(FULL, edge_drop=0.0),
}
DATASETS = ['dblp', 'acm']
results = {ds: run_variants(ds, VARIANTS, **SMOKE) for ds in DATASETS}"""),
    md("## 2. Kết quả"),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))
    report.bar_chart(res, f'Cách bỏ cạnh — {ds.upper()}'); plt.show()"""),
    md("## 3. Chênh lệch so với tiêu chí độ tương đồng của bài báo (điểm %)"),
    code("""diff = {}
for ds, res in results.items():
    ref = summarize(res['DCRN (similarity)'])
    diff[ds] = pd.DataFrame({v: {m: summarize(r)[m][0] - ref[m][0] for m in ref} for v, r in res.items() if v != 'DCRN (similarity)'})
display(pd.concat(diff).round(2))"""),
    md("""### Chênh lệch có lớn hơn dao động giữa các seed không?
Kiểm định Welch t-test trên ACC qua các seed, so similarity với random. Với 10 seed, kiểm định có độ mạnh hạn chế, nên báo cáo kèm độ lớn của chênh lệch."""),
    code("""from scipy.stats import ttest_ind
for ds, res in results.items():
    a = [r['final']['ACC'] for r in res['DCRN (similarity)']]
    b = [r['final']['ACC'] for r in res['DCRN (random)']]
    if len(a) > 1:
        print(ds, ttest_ind(a, b, equal_var=False))"""),
    md("""## 4. Kết luận
Điền sau khi có kết quả.
- Nếu bỏ ngẫu nhiên cho kết quả ngang bỏ theo độ tương đồng, lợi ích của $A^m$ đến từ bản thân việc nhiễu cấu trúc, không phải từ tiêu chí độ tương đồng.
- Nếu "no removal" cũng ngang cả hai, view bỏ cạnh đóng góp rất ít so với nhiễu thuộc tính và diffusion.
- Liên hệ độ lớn của tác động với mật độ đồ thị (DBLP so với ACM)."""),
])

# ---------------------------------------------------------------- 09
save("09_new_dataset.ipynb", [
    md("""# 09 — Đánh giá trên tập dữ liệu mới: Wiki

Wiki (2.405 nút, 4.973 đặc trưng, 11.596 cạnh, **17 lớp**) không nằm trong các tập dữ liệu của bài báo. Đây là đồ thị nhỏ nhưng có nhiều lớp hơn mọi tập của bài báo trừ CORAFULL, nên dùng để kiểm tra DCRN có hoạt động ngoài phạm vi tác giả đã thử nghiệm không.

Bài báo không có cấu hình cho Wiki. Nhóm dùng lại cấu hình của DBLP (lr 1e-4, α 0.2, λ 10, γ 1e3), không tinh chỉnh. Nhóm chạy cả bốn biến thể của Bảng 4 để xem kết luận ablation có còn đúng không."""),
    md("## 1. Dữ liệu"),
    code("""from src.data import load_dataset
g = load_dataset('wiki')
display(pd.DataFrame([{'số nút': g.adjacency.shape[0], 'số đặc trưng': g.features.shape[1], 'số cạnh': g.edges,
                       'số lớp': int(g.labels.max() + 1)}]))
display(pd.Series(g.labels).value_counts().sort_index().to_frame('số nút mỗi lớp').T)"""),
    md("## 2. Chạy các biến thể của Bảng 4"),
    code("""results = run_variants('wiki', TABLE4_VARIANTS, **SMOKE)
display(report.wide_table(results))
report.bar_chart(results, 'Wiki'); plt.show()
report.curve_chart(results, 'ACC', 'Wiki — ACC theo epoch'); plt.show()"""),
    md("## 3. Mức tăng so với Baseline (điểm %)"),
    code("""base = summarize(results['Baseline'])
display(pd.DataFrame({v: {m: summarize(r)[m][0] - base[m][0] for m in base}
                      for v, r in results.items() if v != 'Baseline'}).round(2))"""),
    md("""## 4. Kết luận
Điền sau khi có kết quả. Trích kết quả đã công bố của các phương pháp khác trên Wiki để làm mốc tham chiếu, kèm nguồn.
- DCRN có vượt Baseline trên Wiki không? Thứ tự Baseline < -P < -D < -P-D có giữ như trên các tập của bài báo không?
- Các lớp của Wiki không cân bằng: so ACC với macro F1.
- Với 17 cụm, K = C cho các nhóm readout khoảng 140 nút. Thảo luận xem $\\mathcal L_F$ còn mang thông tin không.
- Learning rate chưa tinh chỉnh làm hạn chế kết luận về khả năng tổng quát hoá."""),
])

print("notebooks written to", OUT)
