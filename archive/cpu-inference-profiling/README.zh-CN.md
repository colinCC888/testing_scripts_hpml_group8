# CPU 推理性能分析

这个目录整理了本次树莓派 CPU perf 任务的代码、原始记录和结果。队友可以检查实验怎么做，也可以重新分析数据或在树莓派上重跑。

## 从哪里看

- 看结论：[结果说明](docs/RESULTS.md)。
- 看图：打开 [index.html](results/reference-2026-10-21/index.html)，或进入 `results/reference-2026-10-21/figures/`。
- 看测试怎么做：[实验参数与方法](docs/EXPERIMENT.md)。
- 按步骤复现：[复现指南](docs/REPRODUCING.md)。
- 看已经验证过什么：[验证记录](docs/VALIDATION.md)。

## 两种复现方式

**只重画已有结果**：普通电脑即可，不需要树莓派、模型或 perf。

```sh
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_results.py
```

输出在 `results/reproduced/`。程序会核对原始文件的 SHA256，并比较重建后的全部分析数值和 CSV。参考数据和已有图片不会被覆盖。

**重新采集实验**：在树莓派的终端中进入这个目录，使用团队原有环境。

```sh
source "$HOME/hpml-gemma/.venv/bin/activate"
python scripts/run_experiment.py --out results/runs/smoke --stage smoke
python scripts/run_experiment.py --out results/runs/full --stage all
python src/analyze_cpu.py --raw-root results/runs/full --out results/runs/full/analysis
```

先运行 `smoke`，确认硬件计数、热点采样和调度记录都正常，再跑完整实验。完整实验大约需要 40–60 分钟，温度和其他负载会影响用时。每次独立实验使用新的输出目录。

`configs/pi5.json` 管理模型位置、perf 位置和版本/哈希要求。默认可使用当前共享树莓派的现有环境；其他机器需要先准备匹配的模型和运行库。重新采集的性能数字会随负载变化，不能保证与参考值逐位相同。

## 当前结果的范围

CPU 利用率 trace、分阶段 perf、线程对照和初步热点定位均已完成。采样发现三段读数据/解包/点积汇编窗口约占 61.2% 的生成阶段周期，memcpy 约占 8.6%。这还没有证明各段代码内部的唯一慢因，也没有实现原生代码加速；具体限制保留在英文结果说明中。

此目录已按 Git 管理组织；上传时提交整个目录。模型、虚拟环境和新实验输出均不会被默认纳入 Git。
