# RHFB-NN：无刷新神经网络相对论 Hartree-Fock-Bogoliubov（PKA1 + D1S）

用神经网络变分求解球形原子核的密度依赖相对论 Hartree-Fock-Bogoliubov
（DDRHFB）基态：粒子-空穴道为完整 PKA1，粒子-粒子道为固定强度 Gogny D1S
配对，奇核用显式阻塞。训练过程中**不对角化 Dirac 或 Bogoliubov
Hamiltonian、不刷新子空间**；Fortran S-RHFB-C 仅在训练结束后作参考对照。

无配对的 RHF 主程序是独立仓库 [RHF-NN](https://github.com/MoChen-5678/RHF-NN)。

## 方法概要

- **正则基变分**：每个 `(q, κ)` 块由网络给出正则轨道因子 `Q` 与占据
  logits，`v²` 由 Fermi 位移保证粒子数；配对张量 `κ = Q (u v) Qᵀ`，
  阻塞态取 `(2j−1)` 等填充。
- **能量**：完整 PKA1 Hartree + Fock（含 ρ-张量、π-PV、重排）与
  J=0 Gogny-D1S 有限程配对能（双高斯多极核，保留全部 Dirac 分量）。
- **训练目标**：`2 E + 10 × 无海分支 barrier`，E 为总能（梯度裁剪随 A 缩放；
  `--energy-objective per_a` 恢复旧的 E/A 目标）。
- **无海近似**：网络因子在 QR 前乘以正能投影 `P₊ = [1 + sign(h − W)]/2`
  （`W = −M`），sign 用 Newton-Schulz 迭代，只做矩阵乘法；投影子由当前场构造，
  最终评估时迭代至自洽。
- **配对空间**：`--min-states-per-kappa 6` 为每个 κ 块补足正则态（高 |κ| 块只有
  1–2 个态时配对能只收敛到 65–75%）；配对振幅符号初值取时间反演相位
  `(−1)^{|κ|−1}`（`--pair-sign-init phase`），避免偶、奇 |κ| 块配对相互抵消而坍缩。
- **批量 Fock 与配对**：块对与 Dirac 分量的交换和配对收缩按 (种类, κ, 分量)
  批量逐元素计算（`dpl_rhf/rhf/fock_batched.py`、`SphericalD1SPairing.energy`）。

## 精度（与 Fortran S-RHFB-C 对比）

同 PKA1+D1S、同 0.1 fm / 20 fm 网格，不含质心修正；参考为 2026-11-05 修正
`PotelHF.f90` 后重新自洽求解的 S-RHFB-C（见[修复记录](docs/POTELHF_REFERENCE_FIX_20261105.md)）。
72 条运行（69 个核素：9 个生产核及 O、Sn、Pb 同位素链）全部按 Σ± 判据收敛。

| 核 | E/A NN (MeV) | E/A Ref (MeV) | Δ(E/A) (keV) | ΔE (MeV) | 配对能 NN / Ref (MeV) | r_ch NN / Ref (fm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O16 | -7.34554 | -7.34894 | +3.40 | +0.054 | -0.083 / 0.000 | 2.8592 / 2.8589 |
| O17 | -7.23351 | -7.23412 | +0.61 | +0.010 | -0.007 / 0.000 | 2.8466 / 2.8465 |
| O18 | -7.30246 | -7.30362 | +1.16 | +0.021 | -5.166 / -5.197 | 2.8377 / 2.8379 |
| O19 | -7.15322 | -7.15466 | +1.43 | +0.027 | -2.839 / -2.904 | 2.8273 / 2.8275 |
| Ca40 | -8.33744 | -8.33778 | +0.34 | +0.014 | -0.042 / 0.000 | 3.5481 / 3.5481 |
| Ca48 | -8.49389 | -8.49493 | +1.03 | +0.049 | -0.156 / 0.000 | 3.5099 / 3.5093 |
| Sn132 | -8.30442 | -8.30493 | +0.51 | +0.068 | -0.050 / 0.000 | 4.7049 / 4.7047 |
| Pb208 | -7.83949 | -7.83991 | +0.42 | +0.087 | -0.056 / 0.000 | 5.5148 / 5.5145 |
| Pb210 | -7.80186 | -7.80237 | +0.52 | +0.109 | -3.069 / -3.191 | 5.5295 / 5.5294 |

全部 72 条：|Δ(E/A)| 平均 2.4 keV，|Δr_ch| 平均 0.46 mfm；配对核（62）平均
ΔE = +0.200 MeV、配对能平均不足 0.29 MeV，闭壳核（10）平均 ΔE = +0.067 MeV。
与 E/A 目标（v3）相比，总能目标在 69/72 条上 |ΔE| 更小、67/72 条配对能更接近参考
（平均 |ΔE| 0.196 → 0.181 MeV）；两者停止轮数在 55/72 条上相同，Adam 对目标的
整体缩放近乎不变，差别主要来自收敛较慢的 O 滴线核。

已知偏差：

- **O30** 仍落在较差的局部极小（ΔE = +2.26 MeV，配对能 −7.53 / −5.88 MeV）；
  **Sn176** 配对未恢复（−0.18 / −2.77 MeV），但总能量差仅 +0.09 MeV。
- 重核的动能、Hartree、Fock 分项与参考差 0.3–2 MeV（总能量差约 0.1–0.2 MeV）。
  把 Fortran 态代入 NN 泛函时各分项吻合到几 keV（`dpl_rhf/compare/`），差异来自
  网络参数化（各轨道修正共用 64 维编码器输出）。Fortran 输出中 5 行
  "(Tensor ...)" 交换项是张量部分的再分解，不能与各通道交换项重复相加。
- 正则轨道对角元 `hνν` 不是 Hamiltonian 本征值；未作波函数重叠匹配，
  不宜直接解释为能谱误差。

数值一致性：批量与逐对 Fock 总能量差 4.5e-13 MeV、梯度相对差 ~1e-15；
批量 D1S 配对与逐对循环的能量/梯度相对差 < 1e-12。A100 40GB 上 Pb248
（capacity 240/92，κ 8/7）每轮前向+反向 0.77 s，峰值显存 8.3 GiB。

## 安装

```bash
conda env create -f environment.yml
conda activate dpl-rhf
pip install -r requirements.txt
pip install -e .
```

## 训练与评估

训练必须在资源守护启动器内运行：`scripts/run_rhfb_limited.py`（cgroup v2 内存限制）
或 `scripts/run_rhfb_procguard.py`（进程级采样守护）；用 `RHFB_AUTHORIZED_GPUS`
指定允许使用的 GPU。

```bash
export RHFB_AUTHORIZED_GPUS=0
python scripts/run_rhfb_procguard.py --memory-mib 8192 --gpu-indices 0 \
  --gpu-memory-mib 12288 --timeout-seconds 86400 \
  --report outputs/execution/train_Pb208.json -- \
  python -u -m dpl_rhf.cli.rhfb_spherical_train --z 82 --n 126 \
    --capacity-n 240 --capacity-p 92 --kappa-limits 8 8 --min-states-per-kappa 6 \
    --lr 2e-3 --logit-lr 5e-2 --converge-sigma-kev 10 --convergence-patience 20 \
    --sigma-lr-patience 100 --min-lr 2e-5 --epochs 20000 \
    --device cuda --cuda-budget-mib 12288 --out outputs/rhfb_spherical/Pb208

# 训练后自洽评估（迭代无海投影与配对符号至收敛）
python scripts/run_rhfb_procguard.py ... -- \
  python -u -m dpl_rhf.cli.rhfb_spherical_train --z 82 --n 126 \
    --capacity-n 240 --capacity-p 92 --kappa-limits 8 8 --min-states-per-kappa 6 \
    --device cuda --cuda-budget-mib 12288 \
    --evaluate-only outputs/rhfb_spherical/Pb208/training_checkpoint.pt \
    --evaluate-state last --out outputs/rhfb_spherical/Pb208_eval
```

常用选项：`--block-n/--block-p`（奇核阻塞轨道）、`--pairing {d1s,none}`、
`--initial-model`（从相邻核或较小正则空间热启动，结构不同时按 (species, κ, n) 映射）、
`--resume`、`--graph-offload`、`--radial-basis-size`、`--energy-objective {total,per_a}`。

**按 Σ± 收敛停止**：

| 选项 | 含义 |
| --- | --- |
| `--converge-sigma-kev 10` | n、p 的 Σ₊ = V+S、Σ₋ = V−S 在全部内部网格点上的最大窗口变化小于该值即达标；`--epochs` 只是安全上限 |
| `--convergence-window 10` | 变化取当前与 10 轮前之差 |
| `--convergence-patience 20` | 须连续 20 轮达标，避免振荡场偶然跌破阈值 |
| `--sigma-lr-patience 100` | Σ± 变化 100 轮无 10% 改善则学习率减半 |
| `--min-lr 2e-5` | 学习率下限，防止停滞造成"假收敛" |
| `--reset-lr` | 与 `--resume` 合用：从初始学习率重新调度 |

`history.csv` 逐轮记录能量、配对能、化学势、Σ± 变化与连续达标轮数；
`summary.json` 的 `convergence` 字段记录是否收敛、轮数、最终变化与学习率。

## 批量流程（远程 8×A100）

| 脚本 | 作用 |
| --- | --- |
| `scripts/remote_gpu04_queue.sh` | 先跑测试，再训练并评估生产组核 |
| `scripts/remote_gpu04_dripline.sh` | O、Sn、Pb 同位素链逐核训练（相邻核热启动） |
| `scripts/remote_converge_sigma.py` | 从上一阶段续训或热启动全部运行至 Σ± 收敛并自洽评估（如 `--tag vE --warm-from-tag v2 --min-states-per-kappa 6 --extend-kappa 8 8 --patience 20 --sigma-lr-patience 100 --energy-objective total`） |
| `scripts/remote_fortran_queue.sh`、`remote_fortran_chains.sh` | 生成 S-RHFB-C 参考（`scripts/fortran_rhfb_reference.py` 写输入、解析输出） |
| `scripts/build_rhfb_observables.py` | 整理观测量、单粒子能级、各耦合道能量三张 CSV |
| `scripts/compare_rhfb_fortran.py` | 摘要级 NN 与 Fortran 对比 |
| `scripts/audit_potelhf_direct.py` | 在 Fortran 密度上检查 NN Hartree 项 |
| `scripts/dripline_analysis.py` | 双中子分离能与滴线 |

## 测试

```bash
python -m pytest -q dpl_rhf/tests
```

覆盖 D1S 配对与独立角动量参考、球形 RHFB 后端、配对空间、批量/流式 Fock、
密度矩阵 RHF 及 ADF 核。

## 项目结构

```text
dpl_rhf/cli/rhfb_spherical_train.py  # 训练与评估入口
dpl_rhf/rhf/hfb_backend.py           # 球形 RHFB 后端（无海投影、配对、Fermi 位移）
dpl_rhf/rhf/hfb_trainer.py           # 训练循环、Σ± 停止、学习率调度、热启动映射
dpl_rhf/rhf/                         # PKA1 泛函、Fock（批量/流式）、D1S 配对、核函数
dpl_rhf/models/canonical_hfb_net.py  # 正则轨道与占据网络
dpl_rhf/training/                    # 逆 Hamiltonian 分支约束、正能投影
dpl_rhf/compare/                     # Fortran 输出读取与在 NN 泛函上评估 Fortran 态
dpl_rhf/rhfb/                        # 资源守护与 D1S 角动量参考实现
dpl_rhf/tests/                       # 数值与接口验证
scripts/                             # 守护启动器、批量流程、参考与数据整理
docs/                                # 实施记录与物理决策
```

## 文档

- [实施记录](docs/BLOCKED_RHFB_IMPLEMENTATION.md)、[物理决策](docs/PHYSICS_DECISIONS_20261015.md)
- [无海 sign 响应审查](docs/NO_SEA_SIGN_RESPONSE_REVIEW_20261015.md)
- [无刷新求解器原理](docs/NO_REFRESH_THEORY_AND_WORKFLOW.md)
- [PotelHF 参考修复](docs/POTELHF_REFERENCE_FIX_20261105.md)

训练输出、检查点、参考文献 PDF 与数据压缩包不纳入版本库（见 `.gitignore`）。
授权说明见 [LICENSES.md](LICENSES.md)。
