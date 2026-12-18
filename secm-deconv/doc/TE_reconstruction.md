# 0.11.2：TE区域的软分离特征重建

## 已重建其他特征：只补算TE（推荐）

2026-11-15新增 `reconstruct-te` 入口，读取已有 `weighted_fragments.bed.gz`（也支持未压缩BED）的最后三列 `p_maternal,p_embryo,p_unknown`，不重新计算来源概率，不重建其他片段特征，无需bundle或推断模型。

在0.11.2工具目录执行：

```powershell
python scripts/secm_deconv_legacy.py reconstruct-te --input-separated "D:/Documents/游离DNA/结果图/deconv_clean/results/separated_fragmentomics_features" --output "D:/Documents/游离DNA/结果图/deconv_clean/results/rebuilt_TE" --te-dir "D:/Documents/codex_work/deMaternal/TE" --fasta "实际路径/hg38.fa" --min-length 1 --max-length 600
```

输入既可以是包含所有样本子目录的根目录，也可以是含加权BED的单个样本目录。输出仅创建 `输出目录/样本名/TE/`，不复制加权BED。默认只纳入常染色体；如原重建包含其他染色体，使用 `--include-non-autosomes`。默认最后三列为来源权重，可通过 `--weight-columns 7,8,9` 指定实际的1-based列号。

也允许将output设为input-separated同一路径，在原样本目录下新增TE子目录；已有其他文件不会被写入。只要任一样本的目标TE目录已存在，命令会在计算前报错，要求另选输出目录，不静默覆盖。完整TE特征需要FASTA及配套.fai，因此该入口要求显式传入FASTA。

## 同时重建所有特征：separate

在已完成 infer 的环境中，使用更新后的 0.11.2 源码运行。无需重新 extract、train-reference 或 infer；沿用现有 bundle 和来源后验。

为确保使用更新后的旧版源码，优先进入 `D:/Documents/游离DNA/代码工具/deconvolution_legacy_v0.11.2`，将下面命令的 `secm-deconv` 替换为 `python scripts/secm_deconv_legacy.py`。若环境中的 `secm-deconv` 已安装该目录代码，则可以直接使用。

```bash
secm-deconv separate --bundle results/features --model results/inference2 --output results/separated_with_TE --fasta /path/to/hg38.fa --te-dir D:/Documents/codex_work/deMaternal/TE --min-length 1 --max-length 600
```

`--fasta` 请替换为实际 hg38 FASTA（需配套 .fai）。如果冻结特征配置已经记录了可用 FASTA 路径，可以省略该参数。不提供可用 FASTA 时仅重建长度、短片段比例和 RSD，MDS/CCCA 输出 NaN，不生成 EM5 表。原有 FSC/FSR/FSD/rMDS、核小体等参考参数可以同时添加，原功能保持不变。

新参数：

|参数|默认值|含义|
|---|---|---|
|`--te-dir`|未启用|包含各家族 BED/BED.gz 和 TE.info 的目录|
|`--te-info`|目录下 TE.info|可覆盖家族和长度信息表路径|
|`--te-genome-length`|2875254618|RSD使用的基因组长度，与原 calcTErsd.py 默认值一致|
|`--te-overlap-mode`|pairs|pairs复现原bedtools intersect -f 0.5；unique为每片段每家族只计一次|

TE.info 无表头，每行前三列为家族名称、区间数量、用于归一化的总长度。已支持用户提供的 DNA、LTR、LINE-other、LINE.L1、SINE.Alu、SINE.MIR。

## 输出

每个样本目录新增：

```
TE/summary.tsv
TE/provenance.json
TE/embryo/summary.tsv
TE/embryo/Length/embryo.SINE.Alu.length.txt
TE/embryo/EM5/embryo.SINE.Alu.EM5_stats.txt
TE/maternal/...
TE/observed/...
TE/unknown/...
```

每个家族都有相应 Length、EM5 文件。`embryo` 为去噪后重点使用的结果；`observed` 为本次重建所纳入片段的未加权对照，便于在完全相同的长度和可编码范围内比较。它不保证等于历史全BED结果。

summary 列包括各家族加权总数、≤150bp短片段数/比例、50–150bp短片段数/比例、TE注释长度、全样本来源加权片段总数、RSD、有效motif末端质量、MDS和CCCA频率。EM5含全部256种4-mer、左右端计数/频率及双端合并计数/频率。

## 计算定义与原脚本的对应

1. 全程只纳入 `min_length <= L < max_length <= 600` 且能由冻结编码器分配来源概率的片段。600bp本身也排除。染色体筛选沿用冻结编码器。原compLength上界为包含600bp；这里按用户要求统一为严格小于600bp。
2. 单个TE注释区间与片段的交叠长度必须≥片段长度50%。默认保留多个符合条件注释的重复匹配，严格对应原compTEfrag.sh的默认intersect行为；不能把多个各自不足50%的区间合并后判为命中。不同家族允许重复归属。
3. 胚胎加权计数为命中片段的 `p_embryo` 之和，长度谱和各项指标由此计算，无硬阈值。三个来源加权计数相加等于observed计数，pairs模式包含匹配的重复计数。
4. 原calcTEshortFrag.py定义的是≤150bp，保留为`short_le150_ratio`；另外单独给出`short_50_150_ratio`，避免与50–150bp混淆。分母为该家族所有本次纳入的加权片段数。
5. 左端motif是参考基因组[start,start+4)，右端为[end-4,end)的反向互补。与compEM5相同，只处理BED第6列为+/-的片段，但两端都统计，不按该列只取单端；频率分母包含有效链向但末端序列含N的片段，因此全256种频率和可能小于1。
6. MDS对合并有效4-mer重新归一化，再计算Shannon熵并除以log2(256)=8，与calcTEmds.py一致；CCCA为双端合并频率，与calcTEmotif.py默认一致。
7. `RSD=(家族来源加权片段数/TE.info总长度)/(全样本同来源加权片段数/genome_length)`。全样本分母包含未命中TE的片段，但与本次1–599bp等纳入规则一致。TE.info长度原样保留，不静默改为区间并集长度。
8. 无来源质量/家族零计数时，比例和熵为NaN（原短片段脚本可能给0）；这避免把无数据解释成低多样性或低短片段比例。长度计数为浮点期望计数，旧calcTEshortFrag.py按整数读取，不能直接重新处理这些加权表；summary已原生完成计算。

这些结果是来源后验加权重建，并不消除来源推断本身对长度的依赖。新增TE输出不改变母源比例和单片段概率。
