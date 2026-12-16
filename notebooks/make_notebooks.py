"""Sinh các notebook Colab cho thực nghiệm ablation.

Chạy từ thư mục gốc của repo: python notebooks/make_notebooks.py
Sửa file này, không sửa trực tiếp các file .ipynb được sinh ra.
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

SETUP_MD = """## Thiết lập
Ô bên dưới tự nhận biết môi trường:
- **Google Colab:** dùng repo tại `MyDrive/clustering`, hoặc tự `git clone` nếu chưa có. Chọn **Runtime → Change runtime type → GPU**, rồi **Runtime → Run all**.
- **Kaggle:** bật **Internet** và **GPU** trong phần Settings của notebook. Ô bên dưới tự `git clone` repo vào `/kaggle/working/clustering`. Nếu có kết quả đã chạy ở nơi khác, tải thư mục `runs/` (các file `.json`) lên thành một Kaggle Dataset rồi gắn vào notebook; ô bên dưới tự chép vào `results/runs/`. Tương tự với thư mục `raw/` chứa các file dữ liệu `.zip`.
- **Máy cá nhân:** dùng repo đang mở.

Dữ liệu được tự tải về `data/` ở lần dùng đầu tiên. Mỗi lần chạy xong được lưu vào `results/runs/<dataset>.json`, trọng số pretrain lưu ở `checkpoints/`, tất cả nằm trên Drive. Nếu Colab bị ngắt kết nối, chạy lại notebook sẽ tiếp tục từ chỗ dừng. Các notebook dùng chung cache, nên một biến thể đã chạy ở notebook này sẽ được dùng lại ở notebook khác.

**Số seed.** Mỗi cấu hình chạy `N_SEEDS = 10` seed như bài báo; kết quả là trung bình ± độ lệch chuẩn qua các seed.

**Chạy lại nhanh.** Khi `results/runs/` đã có kết quả, Run All chỉ đọc cache và in bảng, không huấn luyện lại. Thư mục này cần đi kèm repo khi nộp.

**Chạy thử.** Đặt `SMOKE_TEST = True` (hoặc biến môi trường `DCRN_SMOKE=1`) để kiểm tra toàn bộ notebook trong vài phút: chỉ dùng DBLP, 1 seed, 20 epoch. Kết quả chạy thử được lưu dưới khoá riêng, không lẫn với kết quả thật."""

SETUP_CODE = """import os, sys, subprocess, glob, shutil
REPO_URL = 'https://github.com/eiwik1402/clustering.git'
BRANCH = 'feat/dcrn-model-ablation'

def copy_inputs(repo_dir):
    # Kaggle: chép cache kết quả (thư mục runs/) và file dữ liệu (thư mục raw/) từ các Dataset đã gắn
    for sub, dst in [('runs', 'results/runs'), ('raw', 'data/raw')]:
        for src in glob.glob(f'/kaggle/input/**/{sub}', recursive=True):
            os.makedirs(f'{repo_dir}/{dst}', exist_ok=True)
            for f in glob.glob(f'{src}/*'):
                target = f'{repo_dir}/{dst}/{os.path.basename(f)}'
                if os.path.isfile(f) and not os.path.exists(target):
                    shutil.copy(f, target)

if os.path.exists('/kaggle/working'):  # Kaggle
    REPO_DIR = '/kaggle/working/clustering'
    if not os.path.exists(REPO_DIR):
        subprocess.run(['git', 'clone', '-b', BRANCH, REPO_URL, REPO_DIR], check=True)
    copy_inputs(REPO_DIR)
else:
    try:  # Google Colab
        from google.colab import drive
        drive.mount('/content/drive')
        REPO_DIR = '/content/drive/MyDrive/clustering'
        if not os.path.exists(REPO_DIR):
            subprocess.run(['git', 'clone', '-b', BRANCH, REPO_URL, REPO_DIR], check=True)
    except ImportError:  # máy cá nhân
        REPO_DIR = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

import torch, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from src import utils as report
from src.model import DEVICE
from src.metrics import summarize
from src.utils import PAPER_DATASETS, TABLE4_VARIANTS, FIG5_VARIANTS, run_variants
print('torch', torch.__version__, '| thiết bị:', DEVICE)

SMOKE_TEST = os.environ.get('DCRN_SMOKE') == '1'  # True: chạy thử nhanh (DBLP, 1 seed, 20 epoch)
N_SEEDS = 10
RUN = dict(n_seeds=1, epochs=20) if SMOKE_TEST else dict(n_seeds=N_SEEDS)

def use(datasets):  # các tập dữ liệu sẽ chạy; chế độ chạy thử chỉ dùng DBLP
    return ['dblp'] if SMOKE_TEST else list(datasets)"""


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
2. **Công thức giảm tương quan.** Eq. 5 và 8 lấy trung bình $(S - I)^2$ trên toàn bộ ma trận, nên phần đường chéo chỉ có trọng số $1/N$. Cài đặt đúng nguyên văn công thức làm Baseline-D thấp hơn Baseline. Nhóm làm như mã gốc: lấy trung bình riêng phần đường chéo và ngoài đường chéo rồi cộng lại.
3. **Siêu tham số không nêu rõ.** Số 0.1 trong $\\mathcal N(1, 0.1)$ là độ lệch chuẩn hay phương sai; embedding dùng để bỏ cạnh theo độ tương đồng; cách hàm readout $\\mathcal R$ chia nhóm nút; learning rate và batch size khi pretrain. Nhiễu được tạo lại mỗi epoch như mã gốc.
4. **DICR áp dụng lên đâu.** Eq. 4 và 7 viết DICR trên embedding đã hợp nhất $Z^{v_1}, Z^{v_2}$. Cài đặt đúng nguyên văn làm Baseline-D thấp hơn Baseline trên ACM. Mã gốc tính riêng trên $Z_{ae}$ và $Z_{igae}$ của từng view, với trọng số theo từng tập dữ liệu (ví dụ $0.01\\mathcal L_N^{ae} + 10\\mathcal L_N^{igae}$ cho DBLP, ACM) không có trong bài báo. Nhóm làm theo mã gốc (`dicr_on='branches'`).
5. **Propagated regularization.** Eq. 10 viết $\\mathcal L_R = JSD(Z, \\tilde A Z)$ trên embedding cuối. Cài đặt đúng nguyên văn với $\\gamma = 10^3$ làm mọi biến thể có P giảm mạnh (DBLP: Baseline-P 50.9 so với Baseline 69.5 ACC): số hạng này có thể về 0 khi mỗi hàng của $Z$ có các phần tử bằng nhau (softmax đều), tức embedding bị sụp đổ. Mã gốc tính $\\mathcal L_R$ trên từng lớp của IGAE (3 lớp encoder, lấy trung bình qua hai view, và 3 lớp decoder), không phải trên $Z$. Nhóm làm theo mã gốc (`prop_on='layers'`).
6. **Trọng số pretrain.** Nhóm tự pretrain thay vì dùng checkpoint của tác giả.
7. **Cách báo cáo.** Bài báo không nói lấy kết quả ở epoch nào; mã gốc giữ epoch có ACC cao nhất theo nhãn. So bảng *final* (cách của nhóm) với bảng *best epoch*.
8. **Đồ thị lớn.** Trên PUBMED và CORAFULL, nhóm tính $\\mathcal L_N$ và phần tái tạo cấu trúc trên 4096 nút ngẫu nhiên mỗi epoch, và chạy ít seed hơn.
9. **Readout.** Bài báo không mô tả rõ $\\mathcal R$. Nhóm lấy trung bình trên các nhóm ngẫu nhiên cố định, mỗi nhóm khoảng N/K nút (theo Hình 3), nên $\\mathcal L_F$ phụ thuộc vào cách chia này. Đây là nguyên nhân cần xem trước tiên nếu Baseline-F lệch xa bài báo.
10. **Ngẫu nhiên và phần mềm.** Bài báo dùng PyTorch 1.8 trên RTX 3090, nhóm dùng môi trường Colab hiện tại; các phép tính trên GPU không hoàn toàn tất định."""

CONFIG = """**Cấu hình** (theo phần *Parameters Setting* của bài báo): Adam; lr 1e-3 cho AMAP, 1e-4 cho DBLP, 5e-5 cho ACM, 1e-5 cho CITE/PUBMED/CORAFULL; α = 0.2 (0.1 cho PUBMED); λ = 10; γ = 1e3; K = C; 400 epoch sau pretrain (AE và IGAE mỗi mạng 30 epoch, rồi ghép chung 100 epoch). Kết quả là K-means trên $Z$ sau epoch cuối, lấy trung bình qua các seed. Các biến thể trong cùng một seed dùng chung trọng số pretrain."""

ABLATION_DATASETS_MD = """**Tập dữ liệu.** Ablation chạy trên ba tập DBLP, CITE và ACM. AMAP, PUBMED và CORAFULL không được chạy ablation vì giới hạn tài nguyên tính toán."""

# ---------------------------------------------------------------- 02
save("02_ablation_table4.ipynb", [
    md("""# Thực nghiệm 2 — Ablation DICR và Propagated Regularization (Bảng 4 của bài báo)

**Mục tiêu.** Đo đóng góp của hai thành phần chính của DCRN:
- **D**: Dual Information Correlation Reduction, $\\mathcal L_N + \\mathcal L_F$ (Eq. 5, 8);
- **P**: propagated regularization, $\\gamma\\mathcal L_R = \\gamma\\,JSD(Z, \\tilde A Z)$ (Eq. 10).

| Biến thể | $\\mathcal L_{REC} + \\lambda\\mathcal L_{KL}$ | $\\gamma\\mathcal L_R$ | $\\mathcal L_N + \\mathcal L_F$ | View |
|---|---|---|---|---|
| Baseline (DFCN) | ✓ | | | một view, $(X, \\hat A)$ |
| Baseline-P | ✓ | ✓ | | một view |
| Baseline-D | ✓ | | ✓ | hai view bị biến dạng |
| Baseline-P-D (DCRN) | ✓ | ✓ | ✓ | hai view bị biến dạng |

Baseline của bài báo là DFCN, mã hoá đồ thị gốc một lần. DICR cần hai view nên các biến thể -D dùng Graph Distortion Module.

""" + ABLATION_DATASETS_MD + "\n\n" + CONFIG),
    md("## 1. Chạy bốn biến thể\nMỗi tập chạy `N_SEEDS` seed. Lần chạy nào đã có trong cache thì được đọc lại, không huấn luyện lại."),
    code("""DATASETS = use(['dblp', 'cite', 'acm'])
results = {ds: run_variants(ds, TABLE4_VARIANTS, **RUN) for ds in DATASETS}"""),
    md("## 2. Kết quả của nhóm theo bố cục Bảng 4\nMỗi ô là trung bình ± độ lệch chuẩn qua các seed."),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))"""),
    md("## 3. So sánh với Bảng 4 và độ lệch tương đối\nĐộ lệch tương đối = (nhóm − bài báo) / bài báo × 100."),
    code("""display(pd.concat({ds: report.comparison_table(res, report.PAPER_TABLE4[ds]) for ds, res in results.items()}))"""),
    md("""### 3.1 Báo cáo theo epoch tốt nhất (chỉ để thảo luận)
Mã gốc của tác giả giữ lại epoch có ACC cao nhất, tức là dùng nhãn để chọn epoch. Bảng này cho biết cách báo cáo đó giải thích được bao nhiêu phần chênh lệch. Đây không phải kết quả hợp lệ cho bài toán không giám sát."""),
    code("""display(pd.concat({ds: report.comparison_table(res, report.PAPER_TABLE4[ds], 'best') for ds, res in results.items()}))"""),
    md("""## 4. Mức tăng so với Baseline (điểm %)
Đây là điều ablation cần kiểm chứng: thêm P hoặc D có làm kết quả tăng không. Bài báo báo cáo P tăng 0.5–1.0 và D tăng 3.63 ACC trên DBLP."""),
    code("""gain = {}
for ds, res in results.items():
    base = summarize(res['Baseline'])
    gain[ds] = pd.DataFrame({v: {m: summarize(r)[m][0] - base[m][0] for m in base} for v, r in res.items() if v != 'Baseline'})
display(pd.concat(gain).round(2))"""),
    md("## 5. Biểu đồ\nBiểu đồ cột cho từng tập dữ liệu, và đường ACC theo epoch trên DBLP."),
    code("""for ds, res in results.items():
    report.bar_chart(res, f'Ablation Bảng 4 — {ds.upper()}'); plt.show()
report.curve_chart(results['dblp'], 'ACC', 'Bảng 4, DBLP — ACC theo epoch'); plt.show()"""),
    md(DISCREPANCY_MD),
])

# ---------------------------------------------------------------- 03
save("03_ablation_fig5.ipynb", [
    md("""# Thực nghiệm 3 — Giảm tương quan mức mẫu và mức đặc trưng (Hình 5 của bài báo)

**Mục tiêu.** Tách riêng hai nhánh của DICR để biết nhánh nào quan trọng hơn:
- **S**: giảm tương quan mức mẫu $\\mathcal L_N$ trên $S^{\\mathcal N}_{ij} = \\cos(Z^{v_1}_i, Z^{v_2}_j)$ (Eq. 4, 5);
- **F**: giảm tương quan mức đặc trưng $\\mathcal L_F$ trên readout $\\tilde Z^{v_k} = \\mathcal R((Z^{v_k})^T) \\in \\mathbb R^{d \\times K}$ (Eq. 6–8).

| Biến thể | $\\mathcal L_N$ | $\\mathcal L_F$ | View |
|---|---|---|---|
| Baseline (DFCN) | | | một view |
| Baseline-F | | ✓ | hai view bị biến dạng |
| Baseline-S | ✓ | | hai view bị biến dạng |
| Baseline-F-S | ✓ | ✓ | hai view bị biến dạng |

Như trong bài, không biến thể nào dùng $\\mathcal L_R$. Baseline và Baseline-F-S trùng với Baseline và Baseline-D của notebook 02 (Bảng 4), nên được đọc lại từ cache.

Hình 5 không in số liệu. Phần văn bản của bài nêu: Baseline-F kém hơn Baseline trên DBLP và CORAFULL, Baseline-S tốt hơn Baseline trên mọi tập (+3.60 ACC trên DBLP), và Baseline-F-S tốt nhất. Nhóm so sánh các xu hướng này và các giá trị lấy được từ Bảng 4.

""" + ABLATION_DATASETS_MD + "\n\n" + CONFIG),
    md("## 1. Chạy bốn biến thể"),
    code("""DATASETS = use(['dblp', 'cite', 'acm'])
results = {ds: run_variants(ds, FIG5_VARIANTS, **RUN) for ds in DATASETS}"""),
    md("## 2. Kết quả và so sánh với bài báo\nCác ô '—' là giá trị bài báo không in ra."),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))
display(pd.concat({ds: report.comparison_table(res, report.PAPER_FIG5[ds]) for ds, res in results.items()}))"""),
    md("## 3. Biểu đồ theo bố cục Hình 5"),
    code("""for ds, res in results.items():
    report.bar_chart(res, f'Ablation Hình 5 — {ds.upper()}'); plt.show()"""),
    md("""## 4. Kiểm tra các nhận định định tính của bài báo
Mỗi ô là True khi ACC trung bình của nhóm khớp với nhận định."""),
    code("""acc = lambda res, v: summarize(res[v])['ACC'][0]
claims = pd.DataFrame({ds: {
    'S > Baseline': acc(r, 'Baseline-S') > acc(r, 'Baseline'),
    'F-S ≥ S': acc(r, 'Baseline-F-S') >= acc(r, 'Baseline-S'),
    'F-S ≥ F': acc(r, 'Baseline-F-S') >= acc(r, 'Baseline-F'),
    'F < Baseline (bài báo: chỉ DBLP, CORAFULL)': acc(r, 'Baseline-F') < acc(r, 'Baseline'),
} for ds, r in results.items()})
display(claims)"""),
    md(DISCREPANCY_MD),
])

# ---------------------------------------------------------------- 04
save("04_custom_ablation.ipynb", [
    md("""# Thực nghiệm 4 — Ablation tự thiết kế: bỏ cạnh theo độ tương đồng hay ngẫu nhiên

**Câu hỏi (bài báo không nghiên cứu).** Graph Distortion Module tạo $A^m$ bằng cách bỏ 10% cạnh có hai đầu mút ít tương đồng nhất trong không gian ẩn (Eq. 2). Tiêu chí độ tương đồng này có quan trọng không, hay bỏ ngẫu nhiên 10% cạnh cũng đủ?

| Biến thể | Cách bỏ cạnh để tạo $A^m$ |
|---|---|
| DCRN (similarity) | cosine similarity thấp nhất trên embedding sau pretrain, như bài báo |
| DCRN (random) | cạnh ngẫu nhiên đều, cùng số lượng |
| DCRN (no removal) | $A^m = \\hat A$ (tỉ lệ 0), thêm làm đối chứng |

Các phần còn lại giữ nguyên như DCRN đầy đủ (Baseline-P-D). Dữ liệu: DBLP và ACM. DBLP thưa (3.528 cạnh) còn ACM dày hơn (13.128 cạnh), nên việc bỏ cạnh ảnh hưởng khác nhau trên mỗi tập."""),
    md("## 1. Chạy ba biến thể\nDCRN (similarity) chính là Baseline-P-D của notebook 02, nên được đọc lại từ cache."),
    code("""FULL = TABLE4_VARIANTS['Baseline-P-D']
VARIANTS = {
    'DCRN (similarity)': FULL,
    'DCRN (random)': dict(FULL, edge_mode='random'),
    'DCRN (no removal)': dict(FULL, edge_drop=0.0),
}
DATASETS = use(['dblp', 'acm'])
results = {ds: run_variants(ds, VARIANTS, **RUN) for ds in DATASETS}"""),
    md("## 2. Kết quả\nBảng trung bình ± độ lệch chuẩn và biểu đồ cột cho từng tập."),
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

# ---------------------------------------------------------------- 05
save("05_new_dataset.ipynb", [
    md("""# Thực nghiệm 5 — Đánh giá trên tập dữ liệu mới: Wiki

Wiki (2.405 nút, 4.973 đặc trưng, 11.596 cạnh, **17 lớp**) không nằm trong các tập dữ liệu của bài báo. Đây là đồ thị nhỏ nhưng có nhiều lớp hơn mọi tập của bài báo trừ CORAFULL, nên dùng để kiểm tra DCRN có hoạt động ngoài phạm vi tác giả đã thử nghiệm không.

Bài báo không có cấu hình cho Wiki. Nhóm dùng lại cấu hình của DBLP (lr 1e-4, α 0.2, λ 10, γ 1e3), không tinh chỉnh. Nhóm chạy cả bốn biến thể của Bảng 4 để xem kết luận ablation có còn đúng không."""),
    md("## 1. Dữ liệu"),
    code("""from src.data import load_dataset
g = load_dataset('wiki')
display(pd.DataFrame([{'số nút': g.adjacency.shape[0], 'số đặc trưng': g.features.shape[1], 'số cạnh': g.edges,
                       'số lớp': int(g.labels.max() + 1)}]))
display(pd.Series(g.labels).value_counts().sort_index().to_frame('số nút mỗi lớp').T)"""),
    md("## 2. Chạy các biến thể của Bảng 4\nDùng cấu hình DBLP; in bảng kết quả, biểu đồ cột và đường ACC theo epoch."),
    code("""results = run_variants('wiki', TABLE4_VARIANTS, **RUN)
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
