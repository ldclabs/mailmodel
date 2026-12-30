# mailmodel

[English](README.md)

**`mailmodel`** 是一个纯 Rust 实现的超轻量、零外联邮件安全、反钓鱼、BEC 形近域名检测、单遍 HTML 阅读净化、个性化垃圾邮件识别与 **Gmail 风格六类收件箱自动分类**模型，同时提供逐字节一致的 **Rust**、**TypeScript / WebAssembly** 与 **Python** 软件包。

- **极小且极快**：内置 `DMG6` 双头异构 4-bit + 2-bit 量化垃圾邮件模型仅 **256.4 KiB**（`spam_words.bin`，**`294,912` 个双头特征槽位**）+ `MMC3` 六分类模型 **48.1 KiB**（`category_words.bin`，`16,384 × 6` 个 4-bit 类别槽位），合计仅 **~304.5 KiB**（不含任何明文词表或邮箱地址）；单封邮件（含 MIME 解析、HTML 净化、钓鱼检测、垃圾判定与六分类）中位耗时约 **0.11–0.35 ms**。
- **零网络请求、零运行时外部依赖**：可直接嵌入桌面/移动邮件客户端、SMTP 网关/Milter、Cloudflare Email Workers、浏览器、Python 后端以及 AI Mail Agent 沙箱前置防火墙。
- **三轨解耦架构（避免单一概率模型误伤验证码与账单）**：
  - **轨道 1（`phishing` 确定性安全告警）**：锚文本域名欺骗检测（自动剥离 Proofpoint、Safe Links、AWS SES `/L0/` 等多层追踪改写）、UTS #39 视觉骨架同形字与往来联系人仿冒域（如 `acme-billing.com` 仿冒 `acme.com`）、品牌与邮箱管理员冒充、云存储静态钓鱼页、带密码提示的加密压缩包诱饵、零外链二维码 2FA 钓鱼（Quishing）、内嵌表单与高危双扩展名附件拦截。
  - **轨道 2（`spam` 统计与个性化折叠）**：`DMG6` 双头异构量化统计模型（`229,376` 个 4+4-bit 核心词/词缀/URL 路径、相邻二元词组与 Top-8 跨段落见证词对槽位 + `65,536` 个 2+2-bit 正交二次哈希碰撞抵消槽与 1-skip 跳字句法短语槽 + `32` 维无碰撞文档级稠密结构特征 + 28 词首段显著度超额池化 + 24 词滑窗局部爆发池化，直接在量化离散码上经非对称离散坐标下降精调）、**域名自洽交易信免误伤护栏**，以及可选的**跨设备无冲突合并（CRDT）个性化在线学习器**（`OnlineLearner`）。
  - **轨道 3（`category` Gmail 风格六类收件箱分类）**：开箱支持 **`primary`（主要）**、**`purchases`（购物）**、**`social`（社交）**、**`updates`（动态）**、**`forums`（论坛）**、**`promotions`（推广）** 六类自动归类与置信度输出（`confidence_bps`），融合 RFC 2369/2919/3834 协议头不变量、平台与角色词法及 `MMC3` 多分类离散坐标下降残差模型。
- **默认安全与 AI Agent 脱敏**：未显式验证的 `From:` 绝不自动享有内置品牌豁免；`score_eml` 直接解析顶层 RFC 5322 `Authentication-Results` 与首个外部公网 `Received` 跳点（用 `trusted_authserv_ids` 指定自己的收件服务器，即可忽略伪造的认证头）；单遍 HTML 净化器自动剔除隐藏 CSS 预览文字与脚本，支持零明文脱敏摘要（`redacted_for_agent`）。

---

## 核心算法架构：为什么 ~304.5 KiB 的零词表纯算术模型能做到高精度？

`mailmodel` 不依赖神经网络推理引擎、ONNX Runtime，也不携带动辄数兆字节的明文词典，而是把**低比特量化查找表（LUT）与离散码索引本身作为原生优化空间**，将邮件协议不变量与离散码空间上的直接坐标下降结合在一起。

### 权重表代号含义与渊源（`DMG` 与 `MMC`）

两个内置二进制权重文件均以 4 字节魔数标识其技术渊源与二进制表格式代数：

- **`DMG`（当前为 `DMG6`，`262,560` 字节 / `256.4 KiB`）= dMsg Mail Guard**：源自端到端加密通信与邮件客户端 **[dMsg](https://dmsg.net/)** 的本地零外联邮件防护引擎（在端到端加密场景下，邮件必须在终端本地毫秒级完成安全与垃圾识别，绝不能把邮件正文或元数据上传至云端分类器）；末尾数字 `6` 代表二进制权重表的格式代数。
- **`MMC`（当前为 `MMC3`，`49,272` 字节 / `48.1 KiB`）= MailModel Category**：从 dMsg 独立开源为 `mailmodel` 仓库后新增的 Gmail 风格六类收件箱自动分类二进制权重表格式代数（当前为第 `3` 代）。

### 五项关键算法设计

1. **异构位宽特征分配与零明文词表哈希（`DMG6` 在 `262,560` 字节内容纳 `294,912` 个双头槽位）**
   在 60+ 种语言环境下维护明文词典不仅体积膨胀、泄露训练语料词表，还会因词形变化失配。`DMG6` 在严格保持 `262,144` 字节载荷（外加 `416` 字节标量/稠密特征/码本头）不变的前提下，按特征动态范围实行异构位宽分配：
   - **第一层 Tier 1（`229,376` 个双头 4+4-bit 槽位，每槽 1 字节）**：承载高动态范围的核心词法特征（`163,840` 槽：主题 `s:`、正文 `b:`、4 字符词首/词尾形态学词缀 `pre:`/`suf:`、发件人显示名 `fn:`、本地角色 `loc:` 与 URL 路径词 `up:`）、相邻词组（`40,960` 槽）及跨段落见证词对（`24,576` 槽）。每个头独立拟合 16 级（`0` + `5` 个负向保护质心 + `10` 个正向质心）`(1 + w^2)` 加权 `asinh` 非线性 Lloyd-Max 码本，既保留低至 `-6.7` 的强正常邮件保护盾，又兼顾零点附近的细粒度分辨率。
   - **第二层 Tier 2（`65,536` 个双头 2+2-bit 槽位，每字节紧凑打包 2 个双头槽，占 `32,768` 字节）**：在不增加 1 字节体积的前提下将双头总槽位扩展至 **`294,912`**，对半划分为 `32,768` 个**正交二次哈希（`h2`）碰撞抵消残差槽**与 `32,768` 个 **1-skip 跳字句法短语槽** `(w[t], w[t+2])`（跨越中间冠词、代词或数字捕获 `"verify [your] account"`、`"claim [500%] bonus"` 等动宾/修饰短语骨架）。

2. **直接在量化离散码上执行的非对称离散坐标下降（抵消哈希碰撞与量化舍入误差）**
   传统的“先训练 float32 权重、再四舍五入量化到 4-bit/2-bit”在一封邮件累加 50–200 个哈希槽时会产生严重的舍入误差累积，且无法补偿垃圾词与正常词哈希撞槽带来的相互干扰：
   - `mailmodel` 先通过**精确 64-bit 跨活动准入过滤**（要求特征必须跨越多个独立发件域名与归一化主题模板才允许激活，从源头滤除单一活动噪声），再用连续 AdaGrad 拟合锚点；随后在 CSR 倒排索引上**直接针对离散 4-bit 与 2-bit 码索引运行 Gauss-Seidel 离散坐标下降（Discrete Coordinate Descent）**。
   - `DMG6` 在坐标下降中对高分正常邮件尾部（`logit > +1.8`）施加 **`4.2×` 非对称误判惩罚**。更关键的是，`32,768` 个正交二次哈希 `h2` 槽严格从 `0` 起步并受稀疏零先验约束——只有当翻转某个 2-bit 离散码（`[-0.345, +0.15, +0.345]`）能够实质性抵消 Tier 1 的哈希碰撞或 4-bit 量化舍入残差、显著降低全局非对称损失时才会被点亮。
   - `MMC3` 同样采用精确 64-bit 跨发件源准入（将 16K 槽位的碰撞占用率压缩至干净的 `75.3%`），拟合数据自适应 16 级 `asinh` 单位码本与各类别动态尺度，并通过**六分类 Softmax 离散坐标下降**联合精调全部 `16,384 × 6` 个 4-bit 类别码，最后以按数据源分组的 3 折交叉验证校准各类别温度。

3. **双头混淆专精（General + Bulk Confuser）与对数赔率残差空间的多尺度短语交互**
   传统单头贝叶斯或线性过滤器极易把正规新闻简报和 SaaS 通知误判为垃圾邮件，因为它们与商业垃圾邮件共享 `"unsubscribe"`、`"view in browser"`、追踪链接与营销按钮。
   - `DMG6` 的每个字节同时打包两个专精头：**Head 0（`general`）**区分垃圾邮件与全部正常邮件；**Head 1（`bulk`）**对带退订头/列表头的正常订阅邮件赋予 `3.6×` 权重，专门在看似正规群发邮件的混淆区间内剥离雪靴垃圾邮件（Snowshoe Spam）与联盟营销灰产。
   - 所有二阶特征——相邻词组、1-skip 跳字短语，以及跨全文配对前 8 个最高杠杆词的 **Top-8 跨段落见证词对**（最多 `C(8, 2) = 28` 对，每封邮件严格去重计一次）——均在冻结 Stage A 量化词分后的**对数赔率残差空间（Stage B）**中联合训练，只有产生“非加性意外信息”的组合才会获得非零离散码。

4. **抗良性填充稀释的位置显著度池化与 32 维无碰撞稠密结构特征**
   针对垃圾邮件在短促诈骗话术下方拼接数百词新闻或法律免责声明（Hash-busting / 良性填充）的逃逸手法，`DMG6` 结合了亚线性长度阻尼 `1 / sqrt(max(N, 10))`、**首段前 28 词超额显著度（Lead Excess）**、**24 词滑动窗口局部爆发池化（Window Burst Excess，窗口内重复词只计一次）**，以及 **32 维无碰撞 float32 文档级结构特征**（链接文本密度、纯图 HTML 空壳、免费邮箱 `Reply-To` 偏离、首个外部 `Received` 跳点缺失 `PTR` / 异常 `HELO`、全大写标题比例等），并在 Stage C 基于最终离散表做全局后校准。

5. **单遍 HTML5 净化器紧耦合、交易信自洽护栏与加盐 CRDT 在线学习**
   - 统计模型仅对单遍线性时间 HTML5 净化器提取出的**真实可见文本与剥离跳转包装后的目标链接**评分，一次性剔除 `display:none`、`font-size:0`、`opacity:0`、零尺寸隐藏块、HTML 注释拆词及 Proofpoint/SafeLinks/SES 重定向包装，同时免疫隐藏文本投毒与 AI 提示词注入。
   - 通过认证（`sender_verified = true`）且正文全部链接、`Reply-To` 与发件主域名严格自洽的第一方验证码、账单与电子发票自动受交易信护栏保护，即便来自从未见过的新兴初创公司也不会被统计模型误折叠。
   - 个性化 `OnlineLearner`（`MailGuardStateV1`）采用**加盐 64-bit 收敛型 CRDT 投票日志**（每周期最多保留 1,024 条反馈，支持多端离线交换律与幂等无冲突合并，不存任何明文词条）。

---

## 快速上手

### TypeScript / JavaScript（Node 20+、Cloudflare Workers、Deno、Bun、浏览器）

```bash
npm install mailmodel
```

```ts
import { score, scoreEml, sanitizeHtml, OnlineLearner, init } from "mailmodel";
// 在 Cloudflare Workers 或浏览器中首次调用前初始化一次 WASM：
// import wasmModule from "mailmodel/wasm";
// await init(wasmModule);

// 1. 传入结构化字段评分
const verdict = score({
  subject: "Urgent: your account has been suspended",
  from: "PayPal Support <service@secure-update-center.top>",
  html: '<a href="http://192.0.2.7/login">https://www.paypal.com/signin</a>',
  senderVerified: false, // 仅在你的收件服务器确认对齐 DMARC/DKIM/SPF 通过时传 true
  trustedSenders: ["friend@example.com", "mybank.com"],
  knownCorrespondents: ["Alice Chen <alice@partner.org>"],
});

// 2. 或直接传入原始 RFC 5322 .eml 字节流（自动解析 Authentication-Results 与 MIME）
const emlVerdict = scoreEml(rawEmlUint8Array, {
  defaultAuth: "none",
  knownCorrespondents: ["Alice Chen <alice@partner.org>"],
});

// 3. 单遍 HTML 安全净化与可见文本提取
const clean = sanitizeHtml(rawHtmlString, false);
```

### Python（Python 3.10+，零运行时依赖，`ctypes` 自动释放 GIL）

```bash
pip install mailmodel-sdk
```

```python
import mailmodel

verdict = mailmodel.score(
    subject="您的电子发票已开具",
    from_="星河科技 <billing@xinghe-tech.example>",
    html='<p>请下载电子发票：<a href="https://xinghe-tech.example/dl/1">下载</a></p>',
    sender_verified=True,
)
assert not mailmodel.has_phishing_warning(verdict)
assert not verdict["spam"]["flagged"]
assert verdict["category"]["category"] == "updates"

with open("sample.eml", "rb") as f:
    eml_verdict = mailmodel.score_eml(f.read(), default_auth="none")
```

### Rust

```toml
[dependencies]
mail_model = "1.0"
```

---

## CLI：单封诊断、批量评测与确定性权重训练

```bash
# 诊断单封 .eml 邮件并输出 JSON 判定详情
cargo run -p mailmodel-cli --profile fast -- score tests/fixtures/phish/brand-in-name.eml

# 在 .eml 目录或 .mbox 归档上运行基准评测与回归比对
cargo run -p mailmodel-cli --profile fast -- eval \
  --ham tests/fixtures/ham \
  --spam tests/fixtures/spam \
  --phish tests/fixtures/phish \
  --sent tests/fixtures/sent \
  --auth pass

# 从公开语料重复训练两次并校验字节一致性，输出到新目录
cargo build --profile fast -p mailmodel-cli
python3 scripts/train_public.py /path/to/public-corpora /tmp/mailmodel-candidates
```

训练语料布局和来源见 [英文说明](README.md#public-training-sources-spam_wordsbin--category_wordsbin)。`DMG6`（`262,560` 字节）与 `MMC3`（`49,272` 字节）完全由公开与宽松许可语料确定性训练生成（重复训练逐字节一致），个人邮箱仅用于本地离线评测：

| 缺失认证头默认策略 | 公开留出集垃圾邮件检出（告警或折叠） | 公开留出集垃圾邮件折叠 | 公开留出集正常邮件误折叠 |
| --- | ---: | ---: | ---: |
| `none`（SDK 默认） | 2,316 / 2,621 (88.36%) | 2,244 / 2,621 (85.62%) | 0 / 3,494 (0.00%) |
| `pass` | 2,256 / 2,621 (86.07%) | 2,153 / 2,621 (82.14%) | 0 / 3,494 (0.00%) |

公开留出集包含未参与训练的 Untroubled `2026-10..12`（`2,621` 封垃圾邮件）与 Discourse + Mastodon 多语言模板（`3,494` 封正常邮件，0 封误折叠、仅 1 封告警）；仓库内置 41 封正常样本 0 告警 0 折叠（10/10 垃圾样本、25/25 钓鱼样本全部命中）。在独立的本地真实归档评测中，六分类准确率达 **71.56%**（Macro-F1 **67.77%**，其中论坛类 F1 `95.46%`、社交类 F1 `91.73%`），且在有/无已发送历史与 `pass`/`none` 认证配置下正常邮件误折叠率均严格低于 **0.20%**。

### 批量评分和状态迁移

- Rust 可复用 `TrustContext`，TypeScript 和 Python 可复用 `Scorer`。使用结束后调用 `close()`。Python 也可用 `with`。
- `OnlineLearner` 的状态保留在 Rust 内。批量写入可用 `recordFeedback` 或 `record_feedback`，需要保存时再导出快照。
- 新版 JSON 用十进制字符串表示 64 位标识。旧版精确整数可导入，已被 JavaScript 舍入的数字无法还原。同步前请先升级各设备。
- 每次重置之间最多保留 1,024 条反馈，优先保留显式操作。最近 256 条提供逐封覆盖，较早记录保留较少的特征。旧快照中无法还原为独立事件的历史计数作为单独的基础值保留。

---

## 本地构建与三端一致性测试

```bash
make build   # 编译 WASM + 原生动态库 + TypeScript 产物
make test    # 运行版本一致性检查 + Rust + TypeScript + Python 全量 76 组样本逐项对齐测试
make lint    # 运行 rustfmt、clippy (-D warnings) 与清单一致性校验
python3 scripts/bench_sdk.py   # 构建后运行合成邮件与联系人复用基准
```

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。
