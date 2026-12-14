# BioCross 推理与对照评估

训练和下游分类代码见 `main`。当前分支保留单样本推理和一个完整的 hwd 对照评估入口。

```text
infer_cross_modal.py                    # 单样本推理与绘图
scripts/evaluate_hwd.py                 # 对照数据：推理、统计、全部波形大图
utils/rppg_adapter.py                   # rPPG 幅值适配
utils/phenotype.py                      # 心率、血压提取
utils/metrics.py                        # 波形指标
model/                                 # BioCross 模型
config/TriplemetaVAE3.yaml               # 模型配置
config/rppg_reference_profile.json      # 冻结的训练 PPG 幅值参考
checkpoints/II_Pleth_ABP/model.pth        # 模型权重
```

## 安装和单样本推理

建议 Python 3.10+，在仓库根目录执行。GPU 环境先安装与 CUDA 匹配的 PyTorch。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg

python infer_cross_modal.py --task hwd --record 20261116_211644 --target-modality both --age 25 --gender 1
python infer_cross_modal.py --task II_Pleth_ABP --sample-index 0 --target-modality both
python infer_cross_modal.py --help
```

hwd 输入是 `data/hwd/<record>/wave_30hz.csv`、`summary.json`，支持嵌套记录目录。II_Pleth_ABP 输入是 `Test_data.npy`（N,3,512）和 `Test_meta.npy`（N,4）。模型按 10 秒、512 点工作，等效采样率 51.2 Hz；相机 rPPG 会重采样。年龄归一化范围 26–91 岁，越界截断；男 1、女 0。

单样本 hwd 推理不读取参考 ECG；成对数据请使用下方评估入口。单样本结果默认保存到 `output/<task>/single_sample/`，包括生成波形、图片和 HR/BP 统计。权重放置说明见 [checkpoints/README.md](checkpoints/README.md)。

## 一键评估全部对照记录

```bash
python scripts/evaluate_hwd.py
# 改取 10–20 秒（窗口始终为 10 秒）：
python scripts/evaluate_hwd.py --start 10
# 自定义路径或实际人口信息：
python scripts/evaluate_hwd.py --root data/hwd/对照-4人 --output-dir output/hwd/evaluation --age 25 --gender 1 --ecg-fs 500
python scripts/evaluate_hwd.py --help
```

脚本递归发现每条 `wave_30hz.csv`。每个记录目录需要 `summary.json`、一个包含 JSON `ecgData` 的真实 ECG `.docx`。默认参数按当前数据确认的信息设置：男性、25 岁、参考 ECG 500 Hz。

流程固定为最后确定的方案：

1. 不估计或应用 ECG 时间偏移；真实 ECG 第 0 点作为采集时间零点，按 `CSV t_s[0] + 窗口内时间` 截取。
2. 每条记录默认截取相机波形起点后的 **5–15 秒**（`--start` 可指定起点，窗口固定 10 秒），用 `filtered` 列，重采样至 512 点。
3. 按冻结的训练 PPG 参考进行 **1%/99% 分位数正向线性幅值映射**，不裁剪、不改变极性或心搏时间。
4. 使用原权重生成 ECG；在真实 ECG 完整覆盖的同一窗口统计心率与标准化波形误差。生成 ECG 不再次平移或变形。
5. 输出逐条结果、按人/全体统计、排除重复参考的统计和一张包含全部记录的大图。异常记录写入 `failures.json`，进程返回非零状态，避免静默漏评。

默认 5–15 秒输出到 `output/hwd/evaluation/`。其他起点自动使用独立目录，例如 `--start 10` 输出到 `output/hwd/evaluation_10_20s/`；也可用 `--output-dir` 指定。参考 ECG 必须完整覆盖窗口，否则记录会写入失败清单。起点支持小数。

默认输出内容：

```text
results.csv / results.json       # 逐条指标和重复参考标记
summary.json / report.txt        # 总体、分人和去重统计
failures.json                   # 读取或处理失败的记录
all_records_<start>_<end>s.png / .svg      # 每格上方 rPPG，下方真实 ECG 与生成 ECG 叠加
records/<相对记录目录>/
    generated_ecg.npy            # (1,1,512)，模型原始输出
    waveforms.npz               # 输入、参考与生成波形、原始时间轴
    comparison.png / stats.json # 单条图与详细统计
```

脚本从原始 CSV/DOCX 直接运行，无须之前的评估产物或训练数据硬盘。两路信号按原始时间起点截取，若设备测量存在时间差，它会保留在叠加图和波形误差中。参考 ECG 没有幅值标定，因此波形误差使用各自的 z-score，不是 mV 误差。相机 JSON 内的实验性血压不是实测血压，本评估只生成和评价 ECG。

## 幅值参考与复现

原训练 PPG 不作逐窗 Min-Max。旧相机输入被拉至 `[0,1]`，典型峰峰值为 1.000；训练 PPG 的典型峰峰值约 0.540、标准差约 0.152。默认适配把片段 1%/99% 分位数映射到训练参考 **0.247375 / 0.754233**。日常推理只需随代码保存的 `config/rppg_reference_profile.json`。

如需重新拟合参考，同一个评估脚本提供单独的构建模式：

```bash
python scripts/evaluate_hwd.py --build-profile-from /Volumes/WD_BLACK_b/experiment/cross_modal_re/data/II_Pleth_ABP
# 可用 --profile PATH 将参考保存到其他位置；构建完成后退出，不运行评估。
```

构建模式按原 `main:Dt.py` 的 intra、seed=42、80/10/10 划分恢复训练集，仅用 24,270 个训练窗口，经 624→512 重采样后拟合幅值参考；同时验证恢复出的测试 ECG/PPG 与保存的 `Test_data.npy` 一致。仅只读原始数据，不修改外接盘文件。

单样本 CLI 默认也使用 `reference_quantile`；`--ppg-normalization minmax` 可恢复旧方案，`--ppg-reference-profile PATH` 可替换参考。评估入口固定使用最后的分位数适配方案，不再包含选段和多方案搜索。

当前方案仍需新受试者独立验证；最新评估结果以输出目录的 `summary.json` 为准。

```bash
python -m unittest discover -s tests -v
```

研究引用：BioCross, Information Fusion 123 (2025), 103302. https://doi.org/10.1016/j.inffus.2025.103302
