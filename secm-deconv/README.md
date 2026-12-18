# SECM deconvolution 0.11.3 — joint-workflow-2-perf1

本修订把完整联合编码接回原来的 **extract → train-reference → transform → infer → separate**。这是完整可执行流程，批次模型、背景/残差未知成分、参考污染估计、两种计数似然、比例网格积分、断点续算和片段谱重建均有对应实现及测试。它不代表在真实胚胎数据上已经证明优于0.11.2；来源可辨识性、长度偏性及妊娠预测增益仍须独立验证。

## 1. 安装和版本核验

```bash
pip install -e .
secm-deconv --version
```

性能修订及基准详见 [性能说明](docs/performance_v0113.md)。上一版完整联合模型的参考和特征可复用；本次不要求重新建参考。`transform`默认使用经过核验的编译树后端，可用`--tree-backend python`对照。

必须显示 `0.11.3 (joint-workflow-2-perf1)`。包版本仍是0.11.3，修订号用于区分先前的 `joint-crossfit-1` 和更早的连续长度实现。默认安装已包含scikit-learn和threadpoolctl；LOESS重建需要额外安装 `pip install -e '.[fragmentomics]'`。Python ≥3.10。

如果命令仍指向其他安装，可在本目录执行 `python scripts/secm_deconv_v0113.py --version`，后续将 `secm-deconv`替换为这个入口。

## 2. 主分析完整命令

以下为Linux服务器示例。路径替换为实际路径；参考和推断都使用全新的输出目录。

### 2.1 提取参考联合输入

```bash
secm-deconv extract \
  --manifest reference_manifest.tsv \
  --output models/reference_features_joint \
  --feature-profile joint \
  --fasta /mainsd2/lincy/ref_genome/hg38.fa \
  --gc-column 4 \
  --wps-peaks /mainsd2/lincy/cfDNA/embryo/BED/CC_WPS/cumulus.wps_peaks.hg38.bed \
  --wps-center-column 7 \
  --wps-edge-low 63 --wps-edge-high 103 \
  --wps-reference-status exploratory \
  --max-fragments 10000 --seed 42
```

仅分析常染色体、长度 **1–599 bp**、GC字段有效的片段。`--max-fragments`是每个参考文库的无放回蓄水池抽样上限，用于训练与留出参考谱校准；不是总深度门槛。可增加为50000检查参考稳定性，代价为训练时间和存储增加。混合样本保留全部合格片段。

FASTA须为未压缩文件并有同名`.fai`。WPS参数与旧版相同。若不提供WPS文件，该输入恒为0，实际成为长度+GC+切口序列模型；不应将其称为包含核小体信息的完整对照。`--wps-reference-status independent`仅在图谱确实独立于评估供者时使用。

无需训练单独的切口编码器，也无需`cut_training_manifest.tsv`。该流程不使用高斯长度平滑；旧的`--cut-encoder`等独立编码选项不能用于`joint`配置。

### 2.2 学习联合编码器和参考谱

```bash
secm-deconv train-reference \
  --bundle models/reference_features_joint \
  --output models/reference_joint \
  --folds 3 --score-bins 64 \
  --prior-strength 1 --seed 42
```

这一阶段只读取提取缓存，不重新读取参考BED、FASTA或WPS。默认冻结每个阶段的群体模型，以及参考供者作为目标时所需的留一患者模型。若参考供者很多，可加`--target-manifest mixed_manifest.tsv`，仅建立这份目标清单中需要的患者排除视图，降低训练成本；以后新增的、已在参考中的目标患者若没有对应视图，需要重新训练。全新患者可复用群体模型。

每一来源至少需2名独立供者；排除目标供者后仍需满足此条件。患者ID必须是真实可区分的供者标识，姓名缩写若重名不能作为唯一ID。每阶段分别训练，D3和D5的胚胎参考不会被合并。

训练输出包括`reference_model.json`、`joint_reference.json`、`component_*.json`、`calibration_bundles/`、`reference_crossfit_metrics.tsv`。参考谱保留供者级整数计数，而不是只保存一个均值。

### 2.3 转换混合样本

```bash
secm-deconv transform --manifest manifest.tsv --model models/reference_joint --output results/features_joint_spikein
```

只读取目标BED和冻结模型所指定的FASTA/WPS，参考BED不再需要。若参考文件搬迁，可加 `--fasta /new/hg38.fa --feature-wps-peaks /new/cumulus.wps_peaks.hg38.bed`；FASTA索引及WPS哈希必须与原合同一致。FASTA索引匹配不等于自动证明FASTA每个碱基相同，必须使用相同版本的参考序列。

输出`joint_transform.json`和`scores/*.npz`，保存每个合格BED记录的原始行序号、每个交叉拟合编码器的类别。各编码器的目标类别只与自身参考谱配对。

### 2.4 推断：推荐起点

```bash
secm-deconv infer --bundle results/features_joint_spikein --model models/reference_joint --output results/inference_joint_spikein --maternal-reference-strategy population --reference-coupling cut --reference-draws 512 --grid-points 5001 --likelihood dirichlet_multinomial --dm-concentration 1000 --effective-n 100000 --reference-decontamination off --batch-model shared --shared-batch-sd 0.15 --source-batch-sd 0 --batch-noise-floor 0.15 --unknown-component off --task-workers 2 --workers 1 --resume
```

这是一套明确的分析起点，不是已通过真实数据调优的最优超参数。首次小规模功能检查可用`--reference-draws 64 --grid-points 1001 --effective-n 10000`。DM与multinomial、批次off/shared/hierarchical、未知off/reference/residual应分开做固定其他参数的对照。

`infer`只读取转换后的计数、行序号和参考模型，不再读目标BED。`--resume`只复用输入及统计设置一致的数值缓存；改变先验或模型必须新建输出目录。改变workers不影响统计身份。每个编码器分别执行既有贝叶斯推断，再以等权混合其后验和片段分配，不能把交叉拟合各折当成独立实验相乘。

`population`明确使用独立供者的母源参考。`auto`保留旧版优先配对、其次同批次、最后群体的策略。若目标供者有CC参考，`auto/paired/patient`可以使用该CC作为额外的配对校准参考；它始终排除于目标编码器的监督训练之外，并单独记录在`paired_maternal_meta/counts`中。目标供者的胚胎参考不会作为自己的胚胎校准谱。没有配对CC不影响群体推断。必须区分真实患者ID、胚胎`base_id`和文库`sample`。

### 2.5 软分离和完整重建

```bash
secm-deconv separate --bundle results/features_joint_spikein --model results/inference_joint_spikein --output results/separated_joint_spikein --fasta /mainsd2/lincy/ref_genome/hg38.fa --bins /mainsd2/lincy/ref_genome/hg38_window_1000kb.bed --arms /mainsd2/lincy/ref_genome/hg38.arms.bed --rmds-bins /mainsd2/lincy/ref_genome/hg38.500kb.complete.bed --gc-column 4 --gc-correction loess --gc-method legacy_two_step --peaks /mainsd2/lincy/cfDNA/embryo/BED/CC_WPS/cumulus.wps_peaks.hg38.bed --blacklist /mainsd2/lincy/ref_genome/hg38-blacklist.v2.bed --gap /mainsd2/lincy/ref_genome/gaps.hg38.bed --vntr /mainsd2/lincy/ref_genome/VNTRs.hg38.bed --te-dir /mainsd2/lincy/cfDNA/Tools/cfDNA-epiTE/TE --te-info /mainsd2/lincy/cfDNA/Tools/cfDNA-epiTE/TE/TE.info --min-length 1 --max-length 600 --workers 2 --resume
```

此处`--bundle`直接使用`transform`输出，不需要另建`reconstruction_bundle`。全部可选区域文件须按实际情况提供；不提供对应资源就无法计算对应区域特征。TE目录应有`TE.info`（家族、区间数、总长度三列）和各家族的BED/BED.gz；`--te-overlap-mode pairs`默认复现原始交集逻辑，可选`unique`。rMDS专用长度范围与全局1–599 bp范围取交集。

`separate`重新读BED以取得序列和坐标；不重估来源。读取`fragment_weights/*.npz`的逐片段后验，验证BED哈希、权重文件哈希、记录序号及三来源概率和。不能以样本平均比例替代逐片段权重。

## 3. 模型内部

一个片段输入15维：精确数值长度、6档GC类别、两端WPS保护边界命中数0/1/2，以及切口两侧各`[-4,+4)`的8 bp窗口产生的12个有位置的3-mer（每端6个）。右端按反向互补定向；交换两端做训练增强及预测平均。HGB直接学习这些变量的交互，没有先单独训练序列再把长度独立相乘。

每个阶段按供者交叉拟合。每折分类器由训练供者拟合，留出供者建立该分类器自己的来源评分直方图。混合样本经同一个分类器得到类别计数。评分默认分64个固定等宽区间，对应一个互斥、整数的联合类别视图。

对每个编码器，沿用参考Dirichlet不确定性和供者抽样、来源混合分布、Beta/Dirichlet比例先验、Monte Carlo参考边缘化以及一维/三角比例网格积分。比例后验和片段权重再按折等权平均。这是固定权重的模型平均，不是对一个共享比例在所有折上重复累乘证据。HGB分数本身不是混合样本的母源概率。

没有额外长度似然，也没有高斯平滑。**精确长度作为输入，不等于树模型输出连续**：树分裂和评分分箱仍可能产生不连续权重，重建长度谱不保证完全平滑，必须检查长度偏性与阶跃。联合学习不保证非长度信息必然有增益，不保证消除长度主导。

## 4. 原有模块的使用与边界

| 模块 | 本修订实现 |
|---|---|
| `--batch-model off` | 不作批次校准 |
| `shared` | 评分轴上一至三阶多项式的低维共享log谱偏移；来源/阶段截距分开，来源特异偏移由`--source-batch-sd`收缩 |
| `hierarchical` | 原全局→批次Dirichlet分层，在各编码器评分类别上分别运行 |
| 未知`off` | 两来源模型 |
| 未知`reference` | 使用`blank_reference`，可用于真实背景参考；卵母细胞作为此角色时，解释为提供的背景参考而非已确认污染来源 |
| 未知`residual` | 原留一患者正残差谱，在每个相同编码器空间中学习；不是自由无约束地给每个目标拟合一个未知谱 |
| 未知`auto` | 有背景参考优先背景，否则尝试跨患者残差；不足时回退off并标记 |
| 参考去污染`estimate` | 原Gibbs参考污染模型迁至评分计数空间；可与off或hierarchical批次合用，不能与shared合用 |
| 似然 | `multinomial`或`dirichlet_multinomial`；DM下片段权重解释为条件均值分配，不能宣称精确潜标签后验 |
| 耦合 | `cut`或原`joint`参考耦合；两者均在每个编码器内部执行，编码器之间仍为后验平均 |

批次默认**shared**，未知默认**off**，参考去污染默认**off**。其余主分析统计参数请显式填写。旧分类特征配置及`fit`等接口仍保留为对照；它们不应读取联合模型根目录的一列总计数。对不兼容的输入会报错，不会静默运行假模型。

共享批次在这里是**联合评分尺度**上的迁移，不是完整保留原长度/GC/WPS各轴的技术分解。评分本身与来源相关，完全混杂的批次和来源仍不可辨识；不能仅因启用该模块就宣称排除了技术噪声。`--source-batch-sd 0`仅关闭来源特异偏移，共享偏移仍存在。`hierarchical`的batch-prior/effective-n/global-strength参数在shared下不起相同作用，shared主要由三个SD参数控制。

残差未知成分仅使用与目标**同阶段、同编码器视图**内其他患者的混合样本；每个目标至少需要`--residual-min-groups`名有可用残差的其他患者。参考患者排除视图中若只有一个目标患者，则无法凭空学习残差背景：显式residual会报错，auto会标记后回退off。不能为了启用残差而使用在目标患者上训练的其他编码器。

## 5. manifest与spike-in

必需列仍为`sample bed role stage patient batch`；可选`base_id spike_fraction independent_library contamination_prior_mean contamination_prior_strength`。示例见`examples/joint_reference_manifest.example.tsv`。参考清单仅含`maternal_reference`、阶段明确的`embryo_reference`及可选`blank_reference`；参考`spike_fraction=0`。

盲法in silico spike-in：`role=mixed`，每个模拟样本独立`base_id`，`spike_fraction=0`，真实掺入比例存入独立真值表或`truth_maternal_fraction`。不得把共享原始片段的模拟文库标记为独立实验后相乘。

只有独立建库、比例可靠的物理混合系列才适合按同一个`base_id`联合估计基础污染：同患者、同阶段、同批次，每个成员`independent_library=true`，`spike_fraction`表示过滤后实际片段比例。一个组内跨批次暂不支持，会明确报错。`patient`不能用`base_id`代替；不同胚胎的`base_id`不同。

## 6. 输出与诊断

`maternal_summary.tsv`保留旧版主要列，增加`joint_components`、`model_revision`、患者/批次和排除患者。`base_*`为基础混合物组成，`total_*`包含已知物理掺入，盲法样本二者相同。最终均值与区间由**混合后验重新计算**，不平均各折区间端点。

`base_composition_posterior.tsv`保存最终后验；各折结果和所有诊断完整保存在`components/`，根目录汇总`batch_effects.tsv`、`shared_batch_effects.tsv`、`embryo_reference_contamination.tsv`和`timings.tsv`并标记component。`posterior_predictive_tv`是各折联合评分分布TV的平均，不是原始长度或GC分布的TV，不能直接与旧编码的TV比较。其他数值诊断汇总为折平均，各折差异以原始文件为准。

`fragment_weights/*.npz`为权威逐片段分配；根`source_weights.npz`仅保存适配重建用的样本平均，不能据此自行给片段赋权。`working_arrays/`是磁盘映射累加文件，用于控制内存。`separate`的加权BED最后三列依次为`p_maternal p_embryo p_unknown`。长度、EM5、FSC/FSR/FSD/rMDS及TE等表同时记录observed/maternal/embryo/unknown；胚胎量为权重和，频率按该特征有效胚胎权重归一化，不是整数片段数。

参考内部AUROC见`reference_crossfit_metrics.tsv`，它不是独立来源真值验证，更不是母源比例校准准确性的证明。

参考审计：

```bash
secm-deconv audit-references \
  --bundle models/reference_features_joint --model models/reference_joint \
  --output results/reference_audit_joint \
  --draws 512 --effective-n 10000 --burn-in 100 --batch-model off
secm-deconv report --model results/inference_joint --output results/inference_joint/report.md
```

审计按每个群体编码器的留出参考分别执行，保留component身份，不把不同编码器的评分谱混为同一参考。旧`validate/validate-lopo/sensitivity`为分类计数配置的辅助命令，不能对联合模型根目录总计数运行；联合验证应使用患者独立的真实标签BED spike-in走完整五步流程。

## 7. 迁移和验证

0.11.2、连续长度/切口单独评分版，以及`joint-crossfit-1`的特征缓存和参考谱都不能直接用于新联合主流程。需要重新`extract/train-reference`，之后冻结模型可复用。原有结果目录保留，使用上述带`_joint`的新输出。

测试覆盖完整五步接口、旧配置回归、供者排除、整数评分计数、训练/推断不重复读取BED、三种批次设置、DM似然、参考去污染、真实背景接口、跨患者残差、配对母源、已知掺入独立性、后验混合、逐片段行号/哈希一致性、恢复缓存，以及整体/区域/TE重建。`scripts/validate_joint_cli.py`可生成小型合成数据并执行完整命令链。测试通过证明实现和数值合同，不证明真实胚胎来源已准确溯源。

正式比较建议先冻结独立患者参考，在同一组spike-in上比较0.11.2与本修订的比例偏差、校准斜率、区间覆盖、片段AUROC/Brier及相同长度内的分类表现，再评估重建谱。不要用妊娠标签训练母源编码器，也不要根据最终妊娠测试集选择模型。

