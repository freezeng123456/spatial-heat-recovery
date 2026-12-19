# 从一次移位场的单元平均恢复热响应

[算法与证明 PDF](flux_envelope_recovery.pdf) · [数学正文](flux_envelope_recovery.md) · [上轮证明 PDF](audit/heat_novelty_theory.pdf) · [上轮复现说明](audit/README.md) · [验证结果](validation_summary.csv)

本目录记录 2026 年 12 月 19 日的独立实验。对照 [fa4e21f 的 v6 审计](../v6_experiments/original_baseline_audit.py)，沿用绝热模型。所用移位为 12.5，热响应时刻为 0.08。每个样本只有一次空间扫描，共 N 个归一化单元平均。载荷和传感器均位于左侧四分之一区间。

## 研究结论和限制

先由守恒律构造累计通量，再用两个不同反应系数的单侧障碍问题实施双侧约束。基础包络对最大范数不扩张。越界修正有独立的误差界。第 7 至 10 节给出内部渐近方差及全域达到材料界值时的极限律。[上一稿](audit/heat_novelty_theory.md) 给出累计稳定性、粗网逼近、严格同数据双介质和信息下界。均为待独立审读的研究稿。

| 独立验证样本 | 例数 | 通量 LP | 修正包络 | 正则化非线性最小二乘 |
|---|---:|---:|---:|---:|
| 全部 | 1280 | 0.3658% | 0.3515% | 0.4050% |
| 接近界值的介质 | 384 | 0.3931% | 0.3749% | 0.3546% |
| 全域取同一界值的介质 | 128 | 0.1433% | 0.1610% | 0.4095% |

指标为热响应的平均绝对相对误差。后两行是合计中的两个子集。对照方法与种子见下文。N=1024 时，C 栈包络、Python 栈包络与通用 LP 的中位耗时分别为 1.818、6.683、44.537 毫秒。计时包含热求值，排除数据生成，使用同一反演参数。实际速度依赖硬件与具体实现，统计结论也有各自的介质和噪声条件。

## 先检查已有结果

测试环境为 Linux x86-64，Python 3.12.16。建议在副本中执行，生成数据的命令会覆盖同名 CSV。目录内无预编译可执行文件。请先从仓库根目录进入本目录（`cd flux_envelope`），然后执行以下命令。

~~~bash
python3 -m pip install -r requirements.txt
python3 check_tables.py
python3 demo.py
~~~

check_tables.py 从逐样本 CSV 重算结果，不需 C 编译器。对仓库中的 CSV 包含取值断言。跨库版本重新计算时，优化器对多解的选择可能使严格数值断言失效。demo.py 展示第 6 节图中的首个例子，默认使用 Python 单调栈。向 demo.estimate(y) 传入 N 个有序实读数，N 为 4 的倍数。读数必须是 s0 乘以原始预解式场的单元平均。参数固定为 T=0.08、s0=12.5、p=1/4、f=2 倍左四分之一区间指示函数、0.3≤a≤3。不得把不同归一化、边界条件或取样方式的数据直接送入这里。

## 重新生成实验

~~~bash
cc -O3 -std=c11 -fPIC -shared hull.c -o hull.so
python3 study.py --workers 3 > study.log
python3 aggregate.py > report.log
python3 replay.py > replay.log
python3 boundary.py > boundary.log
python3 assess.py
python3 verify_env.py > verify_env.log
python3 benchmark.py > timing.log
python3 limits.py > limits.log
python3 inference.py > inference.log
python3 heat_limit.py > heat_limit.log
python3 transition.py > transition.log
python3 check_tables.py > check_tables.log
~~~

- envelope.py 和 hull.c 实现同一包络。fast_env.py 通过 ctypes 调用 C。flux_qp.py 实现二次投影。原 LP 与热谱参考分别在 heat_flux_study.py、heat_pair.py。matched_neumann.py 为原始正则化方法的独立实现。h1ols 采用带解析雅可比和盒约束的 trust-region reflective 方法，初值 1.5，最多 25 次函数求值，差分正则因子平方为原始观测平方范数乘以 0.0002。复现原策略，未按测试介质调参，未保证得到全局极小值。
- study.py 输出 legacy、iid、corr、large、stress 五份 CSV。Mean 是基础包络，Energy 是能量投影。Corrected 是尝试过的伴随一阶校正，**不等于**越界修正。SafeOLS、SafeH1 是双侧输出间限幅。summary.csv 由 aggregate.py 产生。replay.csv 是用探索数据开发修正后的回放，非独立验证。
- boundary.csv 是独立验证，Boxshift 是报告中的修正包络。TubeH1、TubeOLS 使用以原累计数据为中心的对称约束带。H1flux 与 H1ols 见 matched_neumann.py。各方法列为热值本身。validation_summary.csv 是按组统计，分母为细网热值。inner 仅排除两个全域端点，不代表该组所有介质与两界一致分离。
- verification.csv 包含独立障碍解、互补性、回代、谱对照等检查。策略迭代和通用 QP 只比到 N=128，更大网格相应列为空。timing.csv 含每次实际耗时和预测值。计时排除了模拟读数和两次预热，受硬件及系统负载影响。
- limits.csv 含 3 种常介质、4 档网格的通量与热误差。at_bound 指通量最大差小于 1e-13。inference.csv 是从拟合数据估计方差的独立覆盖实验。它采用四倍网格反演为真值，另以 verification.csv 对照谱法。
- heat_limit.csv 的每个端点为 512 条新路径，共 1024 条，每条用 4 个网格。transition.csv 是 2 个端点各 256 条路径，每条用 4 档漂移和 3 个网格。actual 与 prediction 分别为热误差除以 sigma/sqrt(N) 后的完整计算和细网模拟极限。行数不是独立路径数。hit 表示有限网格命中材料端点，expected 表示在参考布朗桥网格上使用极限事件的判定。
- study.py 设定独立探索和压力实验的全部种子，boundary.py 设定 920000 起的新种子。其余实验的种子写在同名脚本中。若需查看所有独立验证分组，可直接运行 python3 assess.py。

## 可选排版

实验不依赖排版工具。生成排版稿需系统命令 pandoc，以及 Python 的 typst 0.15.x、PyMuPDF、matplotlib 和 Inter、Latin Modern、Noto Sans/Serif CJK 字体。图表脚本按 Linux 字体路径设置，其他系统需更改 cn 所用字体路径。在本目录依次运行 python3 build_pdf.py 和 python3 make_figures.py。后者向新生成的 PDF 加入四图，不要单独重复运行。Markdown 为数学正文，图由 CSV 及第 6 节的固定种子再生。

本包记录合成实验，未接入现场数据。给定精度下的反演误差界只涉及热值的求积截断。极小时间、大网格、活动界附近的舍入误差和未知相关噪声需要单独评估。
