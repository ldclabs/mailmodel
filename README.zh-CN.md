# mailmodel

[English](README.md)

**`mailmodel`** 是一个纯 Rust 实现的超轻量、零外联邮件安全、反钓鱼、BEC 形近域名检测、单遍 HTML 阅读净化与个性化垃圾邮件识别模型，同时提供逐字节一致的 **Rust**、**TypeScript / WebAssembly** 与 **Python** 软件包。

- **极小且极快**：内置 `DMG3` 双头非线性量化模型仅 **258.2 KiB**（`spam_words.bin`，仅含哈希槽 `u8` 索引与浮点校准参数，不含任何明文词表或邮箱地址）；单封邮件（含 MIME 解析与 HTML 净化）中位耗时约 **0.15–0.6 ms**。
- **零网络请求、零运行时外部依赖**：可直接嵌入桌面/移动邮件客户端、SMTP 网关/Milter、Cloudflare Email Workers、浏览器、Python 后端以及 AI Mail Agent 沙箱前置防火墙。
- **双轨解耦架构（避免单一概率模型误伤验证码与账单）**：
  - **轨道 1（`phishing` 确定性安全告警）**：锚文本域名欺骗检测（自动剥离 Proofpoint、Safe Links、AWS SES `/L0/` 等多层追踪改写）、UTS #39 视觉骨架同形字与往来联系人仿冒域（如 `acme-billing.com` 仿冒 `acme.com`）、品牌与邮箱管理员冒充、云存储静态钓鱼页、带密码提示的加密压缩包诱饵、零外链二维码 2FA 钓鱼（Quishing）、内嵌表单与高危双扩展名附件拦截。
  - **轨道 2（`spam` 统计与个性化折叠）**：`DMG3` 双头模型（通用头 + 专用于区分 `List-Unsubscribe` 正常周报与灰产群发的去混淆副头）、24 词滑窗局部爆发池化、24 维无碰撞长度不变稠密结构特征、**域名自洽交易信免误伤护栏**（保护陌生初创服务与商户发出的正规验证码、收据和电子发票），以及可选的**跨设备无冲突合并（CRDT）个性化在线学习器**（`OnlineLearner`）。
- **默认安全与 AI Agent 脱敏**：未显式验证的 `From:` 绝不自动享有内置品牌豁免；`score_eml` 直接解析顶层 RFC 5322 `Authentication-Results` 与首个外部公网 `Received` 跳点；单遍 HTML 净化器自动剔除隐藏 CSS 预览文字与脚本，支持零明文脱敏摘要（`redacted_for_agent`）。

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
pip install mailmodel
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

with open("sample.eml", "rb") as f:
    eml_verdict = mailmodel.score_eml(f.read(), default_auth="none")
```

### Rust

```toml
[dependencies]
mailmodel = { git = "https://github.com/ldclabs/mailmodel" }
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

# 从公开语料逐字节确定性地重训 crates/mailmodel/src/spam_words.bin
cargo run -p mailmodel-cli --profile fast -- train \
  --ham /path/to/public-ham --spam /path/to/public-spam \
  --ignore archive_owner_token \
  --out crates/mailmodel/src/spam_words.bin
```

---

## 本地构建与三端一致性测试

```bash
make build   # 编译 WASM + 原生动态库 + TypeScript 产物
make test    # 运行版本一致性检查 + Rust + TypeScript + Python 全量 76 组样本逐项对齐测试
make lint    # 运行 rustfmt、clippy (-D warnings) 与清单一致性校验
```

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。
