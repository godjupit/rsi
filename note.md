帮我看一下作者的实验配置

包括所有的实验参数 基础agent 轮次，


## FlashRSI 作者的正式实验配置

作者把同一种 RSI 方法分别放在 **MiniAgent 和 Claude Code** 上，用 **DeepSeek-V4.1-Flash 做题，DeepSeek-V4-Pro 提出修改**。两个基础 Agent 的差别在于系统指令、工具和执行流程。实验演化这些资源，模型权重固定。主实验共 **12 种方法 × 2 种基础 Agent × 4 个源任务集 = 96 组**。下文依据仓库提交 `42d2a30` 的正式实验配置，README 快速开始里的 12 道题和 GPT-5-mini 属于演示。[作者实验协议](docs/experiments/protocol.zh-CN.md) · [正式配置说明](examples/experiments/README.md)

### 1. 基础 Agent、模型和每题预算

Target 指实际做题的 Agent。它的 `max_turns` 限制单道题的交互轮数，`llm.max_tokens` 限制单次模型响应的输出。Worker 根据轨迹生成指令、技能或代码修改，使用单独的配置。在同一数据集上，两种 Target 的这两个上限相同。

| 源任务集 | train / dev / test 题数 | Target 每题最多交互 | Target 单次输出上限 | Target 超时 | Worker 单次输出上限 |
|---|---:|---:|---:|---|---|
| SearchQA | 400 / 200 / 1,400 | 10 轮 | 16,384 tokens | 300 或 600 秒 | 32,768 或 65,536 tokens |
| HotpotQA | 150 / 300 / 300 | 10 轮 | 32,768 tokens | 600 秒 | 32,768 或 65,536 tokens |
| AppWorld | 90 / 57 / 168 | 30 轮 | 8,192 tokens | 600 秒 | 65,536 tokens |
| Terminal-Bench | 20 / 15 / 30 | 100 轮 | 65,535 tokens | 按任务原生时限 | 32,768 或 65,536 tokens |

Terminal-Bench 的 Evo-Harness 使用相同的训练题和测试题，开发集为 0 题。HotpotQA 当前 300 道测试题中，82 道沿用早期划分，218 道换为支持证据完整的题。对照早期成绩时要核对题目 ID。SearchQA 的 16,384 是维护者更正后的正式值。[划分与更正说明](examples/experiments/README.md) · [SearchQA 数据说明](scripts/searchqa_dataset_card.md) · [AppWorld 数据说明](docs/hf-prepared-data.md)

公开配置里，Target 调用名为 `deepseek-flash`，Worker 为 `deepseek-v4-pro`。MiniAgent 和 Claude Code 分别使用 OpenAI 兼容接口和 Anthropic 兼容接口。模型别名会随部署更新。Worker 的 `type: llm` 表示由模型直接生成修改建议，`type: agent` 则让 Worker 通过自己的 Agent 循环操作。Worker 的交互上限、超时、重试、并发及权限要按具体组合查阅。[协议中的模型与接口](docs/experiments/protocol.zh-CN.md) · [两种角色的配置示例](examples/experiments/meta_harness-claude_code-terminalbench.yaml)

### 2. 各方法演化多少轮

下表列的是启动配置中的预算。同一行的预算适用于两种 Target。step 表示算法的一次搜索步骤，epoch 表示按该算法的规则遍历一次训练数据。一次 step 可以生成多个候选并多次调用模型。仅凭轮数无法比较两种方法的 API 成本。

| 方法 | 论文首次提交 arXiv | SearchQA、HotpotQA、AppWorld | Terminal-Bench | 影响一轮工作量的参数 |
|---|---|---|---|---|
| Meta-Harness | [2026-03-30](https://arxiv.org/abs/2603.28052) | 最多 10 步 | 最多 5 步 | 前三个任务集显式设 2 次反思、证据上限 30,000 字符。终端配置仅显式设步数 |
| ADAS | [2024-08-15](https://arxiv.org/abs/2408.08435) | 最多 10 步 | 最多 5 步 | 2 次反思，证据上限 30,000 字符 |
| AHE | [2026-04-28](https://arxiv.org/abs/2604.25850) | 最多 5 步 | 最多 2 步 | 目标分 1.0，调试器最多查看 10 个任务 |
| DarwinX | [2026-07-31](https://arxiv.org/abs/2608.07545) | 最多 10 步 | 最多 5 步 | 初筛规模分别为 10 和 3，合并间隔 3 步 |
| OPRO | [2023-09-07](https://arxiv.org/abs/2309.03409) | 最多 5 步 | 最多 2 步 | 每步请求 4 个候选，保留 20 条历史，提供 3 个示例 |
| EvoPrompt | [2023-09-15](https://arxiv.org/abs/2309.08532) | 最多 5 代，种群 6 | 最多 3 代，种群 4 | 差分进化 DE，轮盘选择，按 top-k 保留个体 |
| RRSI | [2026-09-21](https://arxiv.org/abs/2609.24972) | 5 轮 | 2 轮 | 外层轮数由 T 控制，两类配置均设 k=2、m=2、修复上限 5 |
| SkillOpt | [2026-05-22](https://arxiv.org/abs/2605.23904) | 4 个 epoch，每批 40 题 | 2 个 epoch，每批 5 题 | 反思小批量分别为 8 和 2，编辑预算均为 4，启用快慢更新 |
| GEPA | [2025-07-25](https://arxiv.org/abs/2507.19457) | 1 个 epoch | 1 个 epoch | 反思小批量为 3，Pareto 选择，关闭合并；任务评估预算自动计算 |
| ACE | [2025-10-06](https://arxiv.org/abs/2510.04618) | 1 个 epoch，每批 1 题 | 2 个 epoch，每批 2 题 | 两个问答集最多反思 3 轮，AppWorld 和终端最多 1 轮 |
| ModularRSI | [2026-09-14](https://arxiv.org/abs/2609.14857) | 模块演化 1 个 epoch，再整合 1 个 epoch，每批 40 题 | 同样两个阶段，每批 5 题 | num_rollouts=2，validation_samples=2，编辑预算为 1 |
| Evo-Harness | [2026-08-15](https://arxiv.org/abs/2608.15071) | 单遍训练集，两个问答集每批 10 题，AppWorld 每批 4 题 | 单遍训练集，每批 4 题 | 不另设步数上限。按题数计算，四个任务集依次有 40、15、23、5 批 |

### 3. 一组实验里，三个“轮数”分别是什么

以 **Meta-Harness × MiniAgent × HotpotQA** 为例。Target 每题最多交互 **10 轮**。Worker 也使用 MiniAgent，每次执行最多交互 **100 轮**，超时 1,200 秒，单次模型输出上限 65,536 tokens。外层 Meta-Harness 最多搜索 **10 步**，`num_reflections=2`，最多读取 30,000 个证据字符。Target 与 Worker 均设高推理强度和 `max_retries=1`，run 和 benchmark 的种子都是 42。[完整启动配置](examples/experiments/meta_harness-miniagent-hotpotqa.yaml)

这组历史记录里确实有 **10 次候选试验**。开发集比较了初始版本和 10 个候选，初始版本得分为 239/300，最终选中的候选为 250/300，最后一个候选为 247/300。可见作者保留的是开发集选中的版本。若要比较计算开销，还要统计各候选评估了多少道题、产生了多少次模型调用，以及实际消耗了多少 token。[该组历史记录](docs/public/experiment-data/hotpotqa/meta_harness.json)

### 4. 逐组查全部公开参数

下表每个单元格依次链接 MiniAgent（M）和 Claude Code（C）的原始 YAML。查基础 Agent 的初始目录、允许的工具、模型或时间限制，看 `agent`；查 Worker 与演化超参数，看 `algorithm.worker` 和 `algorithm`；查数据版本、划分和随机种子，看 `benchmark` 和 `run`。YAML 只记录显式启动设置。实际生成了几个候选、选中了哪个版本，可在[历史实验索引](docs/experiments/index.md)按同一组合查看。

| 方法 | SearchQA | HotpotQA | AppWorld | Terminal-Bench |
|---|---|---|---|---|
| Meta-Harness | [M](examples/experiments/meta_harness-miniagent-searchqa.yaml) / [C](examples/experiments/meta_harness-claude_code-searchqa.yaml) | [M](examples/experiments/meta_harness-miniagent-hotpotqa.yaml) / [C](examples/experiments/meta_harness-claude_code-hotpotqa.yaml) | [M](examples/experiments/meta_harness-miniagent-appworld.yaml) / [C](examples/experiments/meta_harness-claude_code-appworld.yaml) | [M](examples/experiments/meta_harness-miniagent-terminalbench.yaml) / [C](examples/experiments/meta_harness-claude_code-terminalbench.yaml) |
| ADAS | [M](examples/experiments/adas-miniagent-searchqa.yaml) / [C](examples/experiments/adas-claude_code-searchqa.yaml) | [M](examples/experiments/adas-miniagent-hotpotqa.yaml) / [C](examples/experiments/adas-claude_code-hotpotqa.yaml) | [M](examples/experiments/adas-miniagent-appworld.yaml) / [C](examples/experiments/adas-claude_code-appworld.yaml) | [M](examples/experiments/adas-miniagent-terminalbench.yaml) / [C](examples/experiments/adas-claude_code-terminalbench.yaml) |
| AHE | [M](examples/experiments/ahe-miniagent-searchqa.yaml) / [C](examples/experiments/ahe-claude_code-searchqa.yaml) | [M](examples/experiments/ahe-miniagent-hotpotqa.yaml) / [C](examples/experiments/ahe-claude_code-hotpotqa.yaml) | [M](examples/experiments/ahe-miniagent-appworld.yaml) / [C](examples/experiments/ahe-claude_code-appworld.yaml) | [M](examples/experiments/ahe-miniagent-terminalbench.yaml) / [C](examples/experiments/ahe-claude_code-terminalbench.yaml) |
| DarwinX | [M](examples/experiments/darwinx-miniagent-searchqa.yaml) / [C](examples/experiments/darwinx-claude_code-searchqa.yaml) | [M](examples/experiments/darwinx-miniagent-hotpotqa.yaml) / [C](examples/experiments/darwinx-claude_code-hotpotqa.yaml) | [M](examples/experiments/darwinx-miniagent-appworld.yaml) / [C](examples/experiments/darwinx-claude_code-appworld.yaml) | [M](examples/experiments/darwinx-miniagent-terminalbench.yaml) / [C](examples/experiments/darwinx-claude_code-terminalbench.yaml) |
| OPRO | [M](examples/experiments/opro-miniagent-searchqa.yaml) / [C](examples/experiments/opro-claude_code-searchqa.yaml) | [M](examples/experiments/opro-miniagent-hotpotqa.yaml) / [C](examples/experiments/opro-claude_code-hotpotqa.yaml) | [M](examples/experiments/opro-miniagent-appworld.yaml) / [C](examples/experiments/opro-claude_code-appworld.yaml) | [M](examples/experiments/opro-miniagent-terminalbench.yaml) / [C](examples/experiments/opro-claude_code-terminalbench.yaml) |
| EvoPrompt | [M](examples/experiments/evoprompt-miniagent-searchqa.yaml) / [C](examples/experiments/evoprompt-claude_code-searchqa.yaml) | [M](examples/experiments/evoprompt-miniagent-hotpotqa.yaml) / [C](examples/experiments/evoprompt-claude_code-hotpotqa.yaml) | [M](examples/experiments/evoprompt-miniagent-appworld.yaml) / [C](examples/experiments/evoprompt-claude_code-appworld.yaml) | [M](examples/experiments/evoprompt-miniagent-terminalbench.yaml) / [C](examples/experiments/evoprompt-claude_code-terminalbench.yaml) |
| RRSI | [M](examples/experiments/rrsi-miniagent-searchqa.yaml) / [C](examples/experiments/rrsi-claude_code-searchqa.yaml) | [M](examples/experiments/rrsi-miniagent-hotpotqa.yaml) / [C](examples/experiments/rrsi-claude_code-hotpotqa.yaml) | [M](examples/experiments/rrsi-miniagent-appworld.yaml) / [C](examples/experiments/rrsi-claude_code-appworld.yaml) | [M](examples/experiments/rrsi-miniagent-terminalbench.yaml) / [C](examples/experiments/rrsi-claude_code-terminalbench.yaml) |
| SkillOpt | [M](examples/experiments/skillopt-miniagent-searchqa.yaml) / [C](examples/experiments/skillopt-claude_code-searchqa.yaml) | [M](examples/experiments/skillopt-miniagent-hotpotqa.yaml) / [C](examples/experiments/skillopt-claude_code-hotpotqa.yaml) | [M](examples/experiments/skillopt-miniagent-appworld.yaml) / [C](examples/experiments/skillopt-claude_code-appworld.yaml) | [M](examples/experiments/skillopt-miniagent-terminalbench.yaml) / [C](examples/experiments/skillopt-claude_code-terminalbench.yaml) |
| GEPA | [M](examples/experiments/gepa-miniagent-searchqa.yaml) / [C](examples/experiments/gepa-claude_code-searchqa.yaml) | [M](examples/experiments/gepa-miniagent-hotpotqa.yaml) / [C](examples/experiments/gepa-claude_code-hotpotqa.yaml) | [M](examples/experiments/gepa-miniagent-appworld.yaml) / [C](examples/experiments/gepa-claude_code-appworld.yaml) | [M](examples/experiments/gepa-miniagent-terminalbench.yaml) / [C](examples/experiments/gepa-claude_code-terminalbench.yaml) |
| ACE | [M](examples/experiments/ace-miniagent-searchqa.yaml) / [C](examples/experiments/ace-claude_code-searchqa.yaml) | [M](examples/experiments/ace-miniagent-hotpotqa.yaml) / [C](examples/experiments/ace-claude_code-hotpotqa.yaml) | [M](examples/experiments/ace-miniagent-appworld.yaml) / [C](examples/experiments/ace-claude_code-appworld.yaml) | [M](examples/experiments/ace-miniagent-terminalbench.yaml) / [C](examples/experiments/ace-claude_code-terminalbench.yaml) |
| ModularRSI | [M](examples/experiments/modular_rsi-miniagent-searchqa.yaml) / [C](examples/experiments/modular_rsi-claude_code-searchqa.yaml) | [M](examples/experiments/modular_rsi-miniagent-hotpotqa.yaml) / [C](examples/experiments/modular_rsi-claude_code-hotpotqa.yaml) | [M](examples/experiments/modular_rsi-miniagent-appworld.yaml) / [C](examples/experiments/modular_rsi-claude_code-appworld.yaml) | [M](examples/experiments/modular_rsi-miniagent-terminalbench.yaml) / [C](examples/experiments/modular_rsi-claude_code-terminalbench.yaml) |
| Evo-Harness | [M](examples/experiments/evoharness-miniagent-searchqa.yaml) / [C](examples/experiments/evoharness-claude_code-searchqa.yaml) | [M](examples/experiments/evoharness-miniagent-hotpotqa.yaml) / [C](examples/experiments/evoharness-claude_code-hotpotqa.yaml) | [M](examples/experiments/evoharness-miniagent-appworld.yaml) / [C](examples/experiments/evoharness-claude_code-appworld.yaml) | [M](examples/experiments/evoharness-miniagent-terminalbench.yaml) / [C](examples/experiments/evoharness-claude_code-terminalbench.yaml) |

### 5. 如果预算有限，先怎么跑

下面是小预算试验建议。若研究问题是“给定相同 token 预算，哪种候选调度更好”，我会先用 **SuperGPQA 小样本 + MiniAgent + Meta-Harness**。选择题按最终答案字母自动评分，便于逐题比较。仓库的 SuperGPQA 示例已经支持固定种子抽题；示例算法用的是 OPRO，换成 Meta-Harness 时需使用 Agent Worker。[数据配置](examples/quickstarts/supergpqa_opro.yaml) · [Meta-Harness 配置](examples/quickstarts/meta_harness.yaml)

- **第一轮先看开销。** 固定 8 道 dev，留 16 道 test，最多提 2 个候选。当前实现先让初始版本做一遍 dev，每个有效候选再做一遍，最后入选版本做一遍 test。因此演化加最终评估最多有 8 × (1 + 2) + 16 = 40 次 Target 单题评估。若要比较初始版本的 test 成绩，再加 16 次。一次单题评估可能包含多个模型响应，Worker 修改候选的 token 也要另计。[演化循环](flashrsi/algorithms/meta_harness/__init__.py) · [最终评估](flashrsi/runner.py)
- **第二轮再测调度。** 例如 4 个候选先做相同的 4 题，只让前 2 个补做另外 4 题，并复用首批结果。候选阶段由 32 次单题评估降到 24 次。这个 25% 只对应候选评估题次。实际节省多少 token，要分别累计 Target 和 Worker 的输入、输出与接口报告的推理用量，避免重复计算。当前 Meta-Harness 对每个候选跑完整 dev，分批筛选需要修改评估逻辑。
- **小样本的用途。** 8 道 dev 每多答对一题就变化 12.5 个百分点，适合判断流程能否跑通、预算主要花在哪里。比较调度方法时应共用题目、初始 Agent 和总 token 预算，在更大的独立测试集上比较效果。

## ADAS 原论文用了哪些 benchmark

Hu、Lu 和 Clune 在 ICLR 2025 的《Automated Design of Agentic Systems》中，用下面五个任务分别搜索 Agent。每个候选在本领域的验证题上运行，得分写入搜索档案，供后续设计参考。表中的验证和测试题数都是作者抽取的实验子集。[正文第 4 节及附录 D、E](https://arxiv.org/html/2408.08435v2) · [作者代码](https://github.com/ShengranHu/ADAS)

| 搜索任务 | 每道题要求 | 验证 / 测试题数 | 每题重复 | 搜索轮数 | 指标 |
|---|---|---:|---:|---:|---|
| ARC | 看网格变换示例，写程序预测新网格。选用边长至多为 5 的简单子集 | 20 / 60 | 5 次 | 25 | 输出网格完全正确的比例 |
| DROP | 读一段文章，回答需要计数、比较或推断的问题 | 128 / 800 | 1 次 | 30 | 答案 F1 |
| MGSM | 解多语言小学数学应用题，提交最终数值 | 128 / 800 | 1 次 | 30 | 正确率 |
| MMLU | 回答跨学科四选一问题 | 128 / 800 | 1 次 | 30 | 正确率 |
| GPQA Diamond | 回答研究生难度的科学选择题 | 32 / 166 | 5 次 | 30 | 正确率 |

迁移实验把在 MGSM 上搜出的前 3 个 Agent 拿到 GSM8K、GSM-Hard、SVAMP、ASDiv，以及 MMLU、DROP、GPQA 上评估。前四个是额外的数学迁移集。后面三个也分别做过本领域搜索。[论文附录 B](https://arxiv.org/html/2408.08435v2#A2)

**对小预算实验的启发。** GPQA Diamond 的 32 道验证题重复 5 次，每个候选共需 160 次单题执行；MGSM 则是 128 次。每次执行还可能包含投票、反思等多次模型调用。作者将主要开销归因于执行和评估候选。论文表 1 中，MGSM 上最好的手工 Agent 为 39.0%，搜出的 Agent 为 53.4%。我会优先用 MGSM 做小规模调度试验，先用自己的执行模型单次答题，记录逐题正确率和实际 token，再决定是否值得搜索。若使用多语言版本，按原始数学题分组划分，可以避免同一题的翻译跨集合。[论文表 1 与成本附录 J](https://arxiv.org/html/2408.08435v2) · [作者 MGSM 实现](https://github.com/ShengranHu/ADAS/tree/main/_mgsm)
