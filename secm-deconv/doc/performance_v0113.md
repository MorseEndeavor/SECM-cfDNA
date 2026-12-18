# 0.11.3性能修订：joint-workflow-2-perf1

日期：2026-11-27。优化执行方式，不改变特征、供者划分、参考抽样数、比例网格、先验、似然、批次模型、未知成分及双端对称规则。没有引入EM或变分近似。

## 1. 使用现有模型

上一版`joint-workflow-2`的参考模型、已提取参考缓存、transform特征包及推断结果均可继续使用，本次不要求重新建参考。若只加速重建，可直接对已有推断结果运行新版separate。

0.11.2分类计数及历史连续长度分支仍可使用原来的推断与重建入口；编译树预测和`--task-workers`针对完整联合评分流程。分类计数模型的infer仍使用`--workers`，显式要求`--task-workers > 1`会报错，不会静默改变模型。

## 2. 树预测

```bash
secm-deconv transform --manifest mixed_manifest.tsv --model models/reference_joint \
  --output results/features_joint_fast --tree-backend auto --batch-size 32768
```

- `auto`：优先从同一JSON树参数构造scikit-learn编译预测器，不反序列化pickle；与原Python后端完成探针核查后启用。运行库不兼容则回退Python，原因写入计时表。
- `native`：强制编译后端，不兼容时明确报错。
- `python`：保留原逐树Python计算，作为数值核对基线。
- 默认批量32768，原内部批量为4096；可依内存调整。分块大小不改变类别定义。
- 有界缓存复用已读取、核验、初始化的编码器，减少多个文库重复加载相同模型。

模型的树、阈值、类别位图、缺失值处理及逐树加法顺序保持一致。启用前会核查编译适配器，测试额外覆盖未知类别和数值阈值两侧。本机基准的预测值及16/64/256类分箱均逐值一致。其他运行环境仍可使用Python后端复核，不因“编译”而直接假定正确。

输出`transform_timings.tsv`和`transform_execution.json`，记录每样本耗时、实际后端、回退原因、分块大小及模型缓存命中。

## 3. 样本级重建并行

```bash
secm-deconv separate --bundle results/features_joint --model results/inference_joint \
  --output results/separated_joint_fast --fasta /actual/path/hg38.fa \
  --bins /actual/path/windows.bed --arms /actual/path/arms.bed \
  --rmds-bins /actual/path/rmds.bed --te-dir /actual/path/TE \
  --min-length 1 --max-length 600 --workers 2 --resume
```

其余GC、过滤、核小体、rMDS和TE参数沿用原命令。每个进程独占FASTA句柄、注释索引及样本输出；一个进程处理分配给它的多个样本，复用参考资源。按有效片段数进行贪心负载分配；父进程按原manifest顺序写出索引和计时，不并发写同一文库。

`--resume`不是按文件夹存在与否跳过。只有输入/参数/注释合同相同，原BED与权重完整性相符，而且完成标记列出的全部输出通过哈希核查，才跳过该样本。缺失或损坏的特征文件会触发该样本重算。完成标记在全部特征导出后原子写入。

旧版输出没有完整性标记，不能直接当作“已经完成”跳过；请用新的输出目录启用本次并行/续跑。改变长度范围、注释或其他统计参数也应新建输出目录，以防旧结果残留。继续补算已有加权BED的TE/区域特征，仍可使用`reconstruct-te`和`reconstruct`命令。

输出`reconstruction_timings.tsv`、`reconstruction_execution.json`及每个样本的`reconstruction_complete.json`。断点完成样本标为resumed。样本权重、1–599 bp筛选、FSC/FSR/FSD/rMDS及TE定义不变。

每个进程持有自己的注释索引，内存会随进程数上升。参考较大时先用2进程；机械硬盘或共享存储可能受IO限制，增加进程不保证更快。

## 4. 推断任务调度

在原infer命令上增加：

```bash
--task-workers 2 --workers 1 --resume
```

`--task-workers`控制完整编码器任务的进程并行，`--workers`仍控制每个任务内部的参考抽样/网格线程。二者不同，CPU占用可能随乘积增加，不能同时无条件拉大。可先测试2×1或3×1，再依据CPU、内存和磁盘情况调整。默认task-workers=1，保持资源使用可控。

**没有将同一编码器内的目标队列拆成互不相见的样本子集。**每个任务保持原来的完整残差参考候选集合、参考匹配、种子和数值缓存，因此未知成分建模不因调度而变化。子进程只写自己的component目录；父进程按冻结组件顺序汇总后验及片段权重，不并发修改同一样本的累加数组。

新增`component_timings.tsv`及`inference_execution.json`。只改变task-workers或workers可以继续使用相同统计身份的断点缓存；改变先验等统计参数仍须新目录。少量极小任务可能因进程启动而更慢；只有两个有效编码器时也不可能产生四个编码器任务并行。

## 5. 本机合成基准

Python 3.14.7、12个逻辑CPU。以下不是临床数据性能，也不是固定硬件上的承诺。

| 工作负载 | 原执行方式 | 新执行方式 | 测得提速 | 一致性 |
|---|---:|---:|---:|---|
| 80,000片段、100棵树、双端对称预测 | Python中位数2.736秒 | 编译中位数1.253秒 | 2.18倍 | 预测值和分箱逐值一致 |
| 4样本×12,000片段、区域与6个TE家族完整重建 | 上一版串行14.580秒 | 2进程8.806秒 | 1.66倍 | 92张特征表及解压加权BED一致 |
| 8样本、2编码器、64类别、128参考抽样、2001比例格点 | 串行8.009秒 | 2任务×1内部线程4.907秒 | 1.63倍 | 后验及来源分配逐值一致 |

树计时不含训练/模型构建。重建计时包含CLI进程启动及输出；推断调度包含进程启动。后两项为单次合成工作负载计时，没有估计运行时间置信区间；不要把三个倍数相乘作为总流程提速。

完整测试115项通过；8条CLI命令链通过。额外验证覆盖三种推断情形（普通DM、跨患者残差、参考去污染）、编译与Python树、不同批量、样本重建并行、损坏输出重算及参数变更拒绝。合成40%母源流程与上一版得到相同估计0.4007118831025863；这是实现核查，不是生物学校准结论。

发布包`validation_reports/`包含测试、命令及基准结果。源码脚本`benchmark_execution.py`、`benchmark_scheduler.py`可在新输出目录复现合成基准；本地存在上一版源代码时，重建对照使用上一版串行，否则使用当前串行后端并在报告中注明。
