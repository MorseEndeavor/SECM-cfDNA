# v0.11.1：软分离片段谱重建

本页描述重建定义；0.11.3联合主流程及编码迁移以根目录README为准。

默认统一保留 **1 ≤ end-start < 600 bp**，即1–599 bp。600和更长片段均不写入weighted_fragments.bed.gz，也不进入任何重建特征。当前命令不接受`--max-length 601`。所有特征还服从冻结编码器的可编码范围：若提取阶段已排除某类长度或缺失GC，separate不会为这些未建模片段外推概率。

无需重新extract/transform、train-reference或infer，直接对既有bundle和推断目录运行新版separate。`--model`必须指向包含source_weights.npz的**推断结果目录**，不是仅含冻结参考谱的models/reference。该命令不会改变原母源估计。

## 基础命令

```bash
secm-deconv separate \
  --bundle results/features \
  --model results/inference2 \
  --output results/separated_v0111 \
  --fasta /path/to/hg38.fa \
  --feature-wps-peaks /path/to/cumulus.wps_peaks.hg38.bed \
  --nucleosome-map CC=/path/to/cumulus.wps_peaks.hg38.bed \
  --nucleosome-map plasma=/path/to/sorted-GSE71378_CH01_hg38.bed \
  --min-length 1 --max-length 600 --max-distance 1000
```

`--feature-wps-peaks`用于重现拟合类别，其SHA256必须与训练参考相同；`--nucleosome-map`用于输出下游距离谱，可重复指定不同图谱，中心按输入BED区间中点计算，与compNucleoDist一致。`--peaks`保留旧接口，生成nucleosome_distance.tsv。距离使用BED start/end，与原脚本一致；不会改动编码器使用end-1的既有合同。

## 全特征命令

以下路径为部署环境中的资源占位符，请替换为实际文件；bin/arms/排除区域和TE必须与BED和FASTA同为hg38。

```bash
secm-deconv separate \
  --bundle results/features --model results/inference2 \
  --output results/separated_v0111 \
  --fasta /path/to/hg38.fa \
  --feature-wps-peaks /path/to/cumulus.wps_peaks.hg38.bed \
  --min-length 1 --max-length 600 \
  --nucleosome-map CC=/path/to/cumulus.wps_peaks.hg38.bed \
  --nucleosome-map plasma=/path/to/sorted-GSE71378_CH01_hg38.bed \
  --max-distance 1000 \
  --bins /path/to/hg38_window_1000kb.bed \
  --arms /path/to/hg38.arms.bed \
  --blacklist /path/to/hg38-blacklist.v2.bed \
  --gap /path/to/gaps.hg38.bed --vntr /path/to/VNTRs.hg38.bed \
  --gc-column 4 --gc-correction off --merge-bins 5 \
  --breakpoint-radius 15 --dinuc-length 167 --dinuc-extend 50 \
  --fotp-n 10 --sotp-upstream 5 --sotp-downstream 10 \
  --region-set DNA=/path/to/DNA.bed.gz \
  --region-set LTR=/path/to/LTR.bed.gz \
  --region-set LINE-other=/path/to/LINE-other.bed.gz \
  --region-set LINE_L1=/path/to/LINE.L1.bed.gz \
  --region-set SINE_Alu=/path/to/SINE.Alu.bed.gz \
  --region-set SINE_MIR=/path/to/SINE.MIR.bed.gz
```

不提供某项资源时，仅跳过相应依赖的特征，并在interpretation.json/reconstruction_qc.json中记录缺失项；不伪造数值。FASTA需要未压缩且配套.fai。无FASTA时仍可计算长度、FSD、FSC/FSR、核小体距离；基序/BP/Dinuc/转移概率/rMDS需要FASTA。

## 输出和与原脚本的关系

每个样本生成以下文件。observed是同一有效片段集合上的原始特征，maternal/embryo/unknown为概率加权特征。

|原脚本|新输出|统计定义|
|---|---|---|
|compFragSize|length.tsv|1 bp长度分布；默认没有≥600 bp行|
|compEM5|EM5.tsv、EM5_left/right.tsv|双端向内4-mer及分别统计；每个有效末端贡献一次对应源权重|
|compBPM|BPM.tsv、BPM_left/right.tsv|左右断点±3 bp，右端反向互补，6-mer|
|compPREM|PREM.tsv、PREM_left/right.tsv|左右片段外侧4-mer，右端反向互补|
|compBP|BP.tsv|断点±15 bp，逐位置碱基频率及原脚本固定hg38背景O/E；要求两端窗口均有效|
|compDinuc|Dinuc.tsv|默认精确167 bp片段、两侧各扩展50 bp，按strand定向；逐位置16种二核苷酸频率/OE|
|compFOTP|FOTP.tsv|单BED strand指示5′端10 bp，一阶条件转移，额外保留最短20 bp限制|
|compSOTP|SOTP.tsv|strand对应断点的基因组窗口[-5,+10)，负链再反向互补；二阶条件转移|
|compNucleoDist|nucleosome_distance_NAME.tsv|双端到最近区间中点的有符号距离，默认±1000 bp|
|compFSD|FSD.tsv|片段中点归属染色体臂；50–449 bp，5 bp长度分箱，修复原代码从65起算造成的错位|
|compute_FSC_FSR|FSC_FSR.tsv|片段中点归属bin；short30–150/intermediate151–280/long281–599，分母为该bin所有保留片段；默认同染色体连续5行bin合并|
|compRMDS|rMDS.tsv|50–450 bp，strand指示单端4-mer，bin内源加权Shannon熵/log256和跨有效bin的Z分数|
|compTEfrag.sh|TE_NAME_length.tsv、TE_NAME_EM5.tsv|每个命名区域集合覆盖片段至少50%；同类区间先按片段局部并集合并，避免重复计数|

FSC/FSR及rMDS中，blacklist/gap/vntr与片段任意重叠即排除。它们不改变全局长度/基序、染色体臂FSD或核小体距离，以匹配原调用中排除文件的作用范围。

新特征表的`embryo_count`、`embryo_frequency`是胚胎重建结果；旧兼容表使用`embryo_expected`和`embryo_frequency`/`embryo_probability`。FSC_FSR和rMDS按source分行，选择`source=embryo`。不建议把权重当整数取整，或先按概率阈值筛片段。三来源模型中必须使用p_embryo，不能用1-p_maternal。

每个来源独立归一化：frequency=该类别sum(p_source)/该特征有效类别sum(p_source)。双端基序按有效末端质量归一化；转移按对应前缀计数归一化；比例先分别累计源加权分子/分母再相除；熵在加权分布上重算。新增表空分母为NaN，避免将无证据写成0；旧表为接口兼容仍保留旧零值规则。rMDS不再把空bin填0后参与Z分数，缺失bin保留NaN。

默认GC correction为off，对应原脚本未安装skmisc时的未校正路径。若需要LOESS，安装`pip install '.[fragmentomics]'`后显式设置`--gc-correction loess`。该项按来源分别计算有效GC均值，在各源bin计数上作直接LOESS趋势校正（非原脚本的两次LOESS近似），负值截0；与未校正原始期望计数区分使用，校正后源间不强制守恒。有效bin/GC变化不足或拟合失败时报错，不会静默跳过。

Dinuc全基因组背景使用FASTA中相邻明确碱基精确计数（过滤N），按编码器是否仅常染色体选择参考序列；每次命令计算一次，所有样本复用。不是均匀1/16背景，也不是每样本重新扫描基因组。

## QC和限制

`interpretation.json`记录拟合全部合格片段数、重建长度过滤数量、过滤前后源质量、长度边界、额外图谱指纹和资源可用性。`reconstruction_qc.json`记录各源加权质量、Kish有效片段数、排除区域数量、资源指纹和缺失项。

仍先核验完整BED指纹、冻结编码器/WPS合同及全部拟合计数；长度过滤发生在该计数累积之后，避免只重建599以下时与既有拟合计数不一致。不要为了长度过滤重做参考谱。

这些是给定当前模型责任权重的期望特征，不能证明单条分子来源，也不能把下游特征置信区间由片段数直接推导；重复使用编码特征会出现向参考谱收缩。用于妊娠结局预测时，参考训练、调参和结局评估应按患者分组隔离。
