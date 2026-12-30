# mailmodel

[English](README.md)

**`mailmodel`** 是一个纯 Rust 实现的超轻量、零外联邮件安全、反钓鱼、BEC 形近域名检测、单遍 HTML 阅读净化、个性化垃圾邮件识别与 **Gmail 风格六类收件箱自动分类**模型，同时提供逐字节一致的 **Rust**、**TypeScript / WebAssembly** 与 **Python** 软件包。

- **极小且极快**：内置 `DMG5` 双头 4-bit 量化垃圾邮件模型仅 **256.4 KiB**（`spam_words.bin`，`262,144` 个双头 4-bit 槽位）+ `MMC2` 六分类模型 **48.1 KiB**（`category_words.bin`，`16,384` 个六分类 4-bit 槽位），合计仅 **~304.5 KiB**（不含任何明文词表或邮箱地址）；单封邮件（含 MIME 解析、HTML 净化、钓鱼检测、垃圾判定与六分类）中位耗时约 **0.2–0.6 ms**。
- **零网络请求、零运行时外部依赖**：可直接嵌入桌面/移动邮件客户端、SMTP 网关/Milter、Cloudflare Email Workers、浏览器、Python 后端以及 AI Mail Agent 沙箱前置防火墙。
- **三轨解耦架构（避免单一概率模型误伤验证码与账单）**：
  - **轨道 1（`phishing` 确定性安全告警）**：锚文本域名欺骗检测（自动剥离 Proofpoint、Safe Links、AWS SES `/L0/` 等多层追踪改写）、UTS #39 视觉骨架同形字与往来联系人仿冒域（如 `acme-billing.com` 仿冒 `acme.com`）、品牌与邮箱管理员冒充、云存储静态钓鱼页、带密码提示的加密压缩包诱饵、零外链二维码 2FA 钓鱼（Quishing）、内嵌表单与高危双扩展名附件拦截。
  - **轨道 2（`spam` 统计与个性化折叠）**：`DMG5` 双头 4-bit 模型（`180,224` 词槽 + `49,152` 相邻二元词组槽 + `32,768` Top-8 跨段落见证词对槽 + `32` 维长度不变稠密结构特征 + 28 词首段显著度超额池化 + 24 词滑窗局部爆发池化，经锚定非对称离散坐标下降精调）、**域名自洽交易信免误伤护栏**，以及可选的**跨设备无冲突合并（CRDT）个性化在线学习器**（`OnlineLearner`）。
  - **轨道 3（`category` Gmail 风格六类收件箱分类）**：开箱支持 **`primary`（主要）**、**`purchases`（购物）**、**`social`（社交）**、**`updates`（动态）**、**`forums`（论坛）**、**`promotions`（推广）** 六类自动归类与置信度输出（`confidence_bps`），融合 RFC 2369/2919/3834 协议头特征、平台与角色词法及 `MMC2` 多分类残差模型。
- **默认安全与 AI Agent 脱敏**：未显式验证的 `From:` 绝不自动享有内置品牌豁免；`score_eml` 直接解析顶层 RFC 5322 `Authentication-Results` 与首个外部公网 `Received` 跳点（用 `trusted_authserv_ids` 指定自己的收件服务器，即可忽略伪造的认证头）；单遍 HTML 净化器自动剔除隐藏 CSS 预览文字与脚本，支持零明文脱敏摘要（`redacted_for_agent`）。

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
mail_model = "0.2"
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

训练语料布局和来源见 [英文说明](README.md#public-training-sources-spam_wordsbin--category_wordsbin)。DMG5 增加字符前后缀特征，训练和评分使用相同的词对去重逻辑。MMC2 按来源分组交叉验证，校准各预测类别的置信度。个人邮箱只用于本地评测。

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
