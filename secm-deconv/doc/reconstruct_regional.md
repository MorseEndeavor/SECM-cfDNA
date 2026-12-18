# 从已有软分离BED重新计算FSC、FSR、FSD和rMDS

输入是已有weighted_fragments.bed.gz：原始BED列后追加p_maternal、p_embryo、p_unknown。新入口复用这些权重，不需要bundle、参考模型或重新infer，不取整或按阈值筛片段，不能用1-p_maternal替代p_embryo。

## 直接运行

在项目目录运行脚本，优先加载同一项目src，避免本机旧安装包：

~~~powershell
python scripts/reconstruct_from_weighted_bed.py --help
~~~

需要使用模块或secm-deconv入口时，在对应环境更新项目：

~~~powershell
python -m pip install -e . --no-deps --no-build-isolation
python -m secm_deconv reconstruct --help
~~~

reconstruct-regional是reconstruct同义命令。已有参考谱和母源估计不用重跑。

## 批量完整命令

以下D:/path/to/为需替换的参考占位符，不是已发现或生成的实际资源。所有资源应与输入同为hg38。PowerShell数组写法可直接复制：

~~~powershell
$regionalArgs = @(
  '--input-separated', 'D:/Documents/游离DNA/结果图/deconv_clean/results/separated_fragmentomics_features',
  '--output', 'D:/Documents/游离DNA/结果图/deconv_clean/results/rebuilt_regional_features',
  '--features', 'FSC,FSR,FSD,rMDS',
  '--bins', 'D:/path/to/hg38_100kb.bed',
  '--merge-bins', '5',
  '--rmds-bins', 'D:/path/to/hg38_500kb.bed',
  '--arms', 'D:/path/to/hg38.arms.bed',
  '--fasta', 'D:/Documents/游离DNA/代码工具/cumulus_embryo/ref/hg38.fa',
  '--blacklist', 'D:/path/to/hg38-blacklist.v2.bed',
  '--gap', 'D:/path/to/hg38-gap.bed',
  '--vntr', 'D:/path/to/hg38-vntr.bed',
  '--gc-column', '4', '--gc-correction', 'off',
  '--rmds-min-length', '50', '--rmds-max-length', '450', '--rmds-ends', 'both',
  '--min-length', '1', '--max-length', '600',
  '--workers', '4'
)
python scripts/reconstruct_from_weighted_bed.py @regionalArgs
~~~

没有的可选排除文件应去掉对应参数。FSC/FSR使用--bins，按同染色体连续--merge-bins行合并；输入已是最终分辨率时改成1。rMDS独立使用--rmds-bins，不经过FSC合并；未给独立文件时可回退到--bins，但推荐显式指定。区域需BED前三列，染色体内排序且不重叠，默认仅使用常染色体并兼容1/chr1。arms应是真正p/q臂区间，不要用整条染色体冒充。

程序从本地样本子目录发现weighted_fragments.bed.gz或.bed，不使用旧sample_outputs.tsv中的Linux绝对路径。每个BED流式读取一次，资源按进程复用；不计算无关序列特征或扫描全基因组背景。内存不足时将workers减到1或2。

必须指定新输出目录，已有样本目录不会覆盖。单样本失败会清理该样本专用工作目录并报错；其他已成功样本可以保留，重试时通过清单选未完成样本并使用新输出。

## 单样本与清单

只计算FSC/FSR/FSD不需要FASTA：

~~~powershell
python scripts/reconstruct_from_weighted_bed.py --bed "D:/path/to/S1/weighted_fragments.bed.gz" --sample S1 --output "D:/path/to/rebuild_single" --features FSC,FSR,FSD --bins "D:/path/to/hg38_100kb.bed" --merge-bins 5 --arms "D:/path/to/hg38.arms.bed" --gc-correction off
~~~

rMDS需FASTA及匹配.fai。也可以输入TSV清单，列为sample和weighted_bed：

~~~text
sample	weighted_bed
S1	S1/weighted_fragments.bed.gz
S2	S2/weighted_fragments.bed.gz
~~~

~~~powershell
python scripts/reconstruct_from_weighted_bed.py --manifest selected.tsv --output rebuilt_selected --features FSD --arms ref/hg38.arms.bed
~~~

清单相对路径按清单所在目录解析。权重不在最后三列时用--weight-columns 7,8,9（一基列号，顺序为母源、胚胎、未知）。默认便捷表为observed和embryo；可用--export-sources observed,maternal,embryo,unknown输出更多来源。combined表始终保留四来源。

## 输出

| 文件 | 内容 |
|---|---|
| FSC_FSR.tsv | 四来源的加权数目、比例与Z分数 |
| FSD.tsv | 染色体臂×5bp长度箱，四来源计数与臂内频率 |
| rMDS.tsv | 独立rMDS bin×来源的有效末端质量、熵和Z分数 |
| embryo.FSC.tsv、embryo.FSR.tsv | 胚胎重建结果，列布局对应原FSC/FSR脚本 |
| embryo.FSD.tsv | region及50-54、55-59…445-449宽表 |
| embryo.rMDS.tsv | region、rMDS_raw、rMDS_z |
| observed.*.tsv | 完全相同输入片段总体上的未加权对照 |
| reconstruction_qc.json | 长度过滤、来源质量、Kish数、参考指纹、熵定义、GC方法和输入摘要 |
| 上级sample_outputs.tsv | 本次样本输出索引 |
| 上级regional_reconstruction.json | 生效配置，明确未重新拟合来源 |

observed只覆盖现有加权BED内的片段，不能补回之前未编码、未输出或已过滤的原始片段。

## 统计定义与原脚本差别

- 全局严格1 <= length < 600；600及以上不进入任何新结果。原FSC脚本允许600，本次按用户要求排除。
- FSC/FSR：片段中点归bin，short30–150、intermediate151–280、long281–599。分母为所有保留片段，因此1–29bp进入总数但不进入三个分子。先累计来源权重，再算比例。
- FSD：中点归染色体臂，50–449bp按5bp分箱，各来源各臂内归一化。当前cumulus_embryo/scripts没有FSD脚本，采用项目保留的compFSD作对照；其(length-65)//5与实际50起点冲突，本次保留修正后的(length-50)//5，不复刻15bp错位。
- rMDS：默认按当前compRMDS实际代码的50–450bp含端点，双端向内4-mer，各有效末端贡献同一片段的p_source，中点归独立bin。原脚本说明文字仍有50–350，但实际条件是50–450；可通过--rmds-max-length显式改变。旧重建器strand单端模式可用--rmds-ends strand复现。
- 熵在来源加权基序频率上重新计算Shannon/log256，再在同来源有效bin间按总体SD计算Z；不把原rMDS直接乘胚胎比例。空质量为NaN，跨binSD为0时Z为NaN，匹配当前原脚本。它是重建谱的熵，不是潜在真实标签熵的后验期望。
- blacklist/gap/vntr与片段任意重叠，则从FSC/FSR和rMDS排除；不改变FSD，匹配原脚本作用范围。排除直接实现，不依赖pybedtools，不会静默失效。
- FSC空分母比例保留NaN，修复原脚本np.divide(where=...)可能留下未初始化值的风险；全零计数Z按FSC原规则为0，不能据此把零来源当作有正常谱。
- GC默认off。需要原FSC两步LOESS时安装scikit-misc，使用--gc-correction loess --gc-method legacy_two_step，各来源用自己的加权GC均值；direct保留旧重建器的一步LOESS模式。GC覆盖/变化不足、缺依赖或拟合失败都明确报错。校正后源间计数不强制守恒，未校正计数保持守恒。
- 不额外按坐标去重，沿用输入上游QC，避免误删同坐标分子。

## separate也可使用新资源参数

从bundle直接分离时，separate同时新增--rmds-bins、--rmds-min-length、--rmds-max-length、--rmds-ends和--gc-method。共享重建器修复双端rMDS及独立分箱；来源推断设置不变。

此功能完善统计实现与资源接入，不会修复现有来源权重的校准误差，也不证明胚胎谱已经生物学纯净。

