//! Full-text NFKC scanner, URL extraction, anti-truncation Markdown-safe tokenization,
//! mixed-script confusable detection, and multilingual lure counters.

use crate::skeleton::{is_invisible_char, is_latin_twin};
use icu_normalizer::ComposingNormalizerBorrowed;
use std::{borrow::Cow, sync::LazyLock};

/// One shared, compact automaton per vocabulary. Bits represent distinct phrases,
/// including overlapping prefixes and terms used by more than one rule.
pub(crate) struct PhraseIndex<const N: usize> {
    matcher: aho_corasick::AhoCorasick,
    bits: Vec<(usize, u128)>,
}

impl<const N: usize> PhraseIndex<N> {
    pub(crate) fn new(groups: [&[&str]; N]) -> Self {
        let mut bits = Vec::new();
        let mut patterns = Vec::new();
        for (group, words) in groups.into_iter().enumerate() {
            assert!(words.len() <= 128);
            for (idx, &word) in words.iter().enumerate() {
                bits.push((group, 1 << idx));
                patterns.push(word);
            }
        }
        let matcher = aho_corasick::AhoCorasickBuilder::new()
            .kind(Some(aho_corasick::AhoCorasickKind::DFA))
            .build(patterns)
            .expect("static phrase vocabulary");
        Self { matcher, bits }
    }

    pub(crate) fn scan(&self, text: &str, word_start: bool) -> [u128; N] {
        let mut hits = [0; N];
        for m in self.matcher.find_overlapping_iter(text) {
            let at = m.start();
            if word_start
                && at > 0
                && text.as_bytes()[at].is_ascii_alphabetic()
                && text.as_bytes()[at - 1].is_ascii_alphabetic()
            {
                continue;
            }
            let (group, mask) = self.bits[m.pattern().as_usize()];
            hits[group] |= mask;
        }
        hits
    }
}

/// Maximum subject bytes scanned.
pub const MAX_SUBJECT_BYTES: usize = 1_800;

/// Maximum plain/visible body bytes scanned.
pub const MAX_BODY_BYTES: usize = 60_000;

/// Maximum distinct words of a message that the learner sees.
const MAX_ONLINE_TOKENS: usize = 64;

const URGENCY_PHRASES: &[&str] = &[
    "act now",
    "action required",
    "as soon as possible",
    "deactivated",
    "deadline",
    "dringend",
    "expire",
    "expires",
    "expiring",
    "final notice",
    "final warning",
    "immediate",
    "immediately",
    "immédiatement",
    "last chance",
    "limited time",
    "locked",
    "restricted",
    "sofort",
    "suspend",
    "suspended",
    "terminated",
    "urgent",
    "urgente",
    "urgently",
    "within 24 hours",
    "within 48 hours",
    "срочно",
    "立即",
    "紧急",
    "尽快",
    "至急",
    "冻结",
    "停用",
    "24小时内",
];

const CREDENTIAL_PHRASES: &[&str] = &[
    "confirm your",
    "contraseña",
    "kennwort",
    "log in to",
    "login to",
    "mot de passe",
    "passwort",
    "private key",
    "reactivate",
    "re-activate",
    "recovery phrase",
    "reset your",
    "secret phrase",
    "security alert",
    "security update",
    "seed phrase",
    "senha",
    "sign in to",
    "unusual activity",
    "update your",
    "validate your",
    "verify your",
    "your account",
    "your mailbox",
    "your password",
    "your wallet",
    "验证您的",
    "核实您的",
    "重置密码",
    "登录密码",
    "助记词",
    "私钥",
    "账号异常",
    "账户异常",
    "パスワード",
];

/// Requests for money. They are ordinary business and count only where the sender's identity is in doubt.
const PAYMENT_PHRASES: &[&str] = &[
    "bank account",
    "bank details",
    "bankverbindung",
    "carte cadeau",
    "conta bancária",
    "coordonnées bancaires",
    "cuenta bancaria",
    "geschenkkarte",
    "gift card",
    "gift cards",
    "iban",
    "routing number",
    "tarjeta regalo",
    "transferencia",
    "transferência",
    "virement",
    "wire transfer",
    "überweis",
    "банковск",
    "реквизит",
    "银行账户",
    "收款账户",
    "新账户",
    "汇款",
    "转账",
    "打款",
    "货款",
    "礼品卡",
    "購物卡",
    "购物卡",
    "振込",
    "口座",
    "ギフトカード",
];

/// What a message about the state of the reader's mailbox says. Words that also mean "email address" (邮箱)
/// or a postal box (Postfach), and `mailbox` by itself ("this mailbox is not monitored"), are in too much
/// ordinary mail.
const MAILBOX_PHRASES: &[&str] = &[
    "dein postfach",
    "ihr postfach",
    "incoming mail",
    "incoming message",
    "mailbox full",
    "mailbox is almost full",
    "mailbox is full",
    "mailbox quota",
    "mailbox storage",
    "messages are on hold",
    "pending message",
    "quarantined message",
    "su buzón",
    "sua caixa de correio",
    "tu buzón",
    "undelivered message",
    "votre boîte mail",
    "your mailbox",
    "ящик переполнен",
    "容量已满",
    "空间已满",
    "邮箱容量",
    "邮箱空间",
    "邮箱升级",
    "升级邮箱",
    "隔离邮件",
    "メールボックス",
];

/// Consonants that no English word begins with, so `0nly` and `0rder` lack an `o`, while `0min` and
/// `0users` lack a space.
const ONSETS_AFTER_O: &[&str] = &[
    "bt", "cc", "ct", "ff", "ld", "nc", "nl", "pp", "pt", "rd", "rg",
];

/// What stands before a capital `I` in some names: `McIan`, `DiIulio`, `DeIuliis` and the Irish `tIarla`.
const PREFIXES_BEFORE_I: &[&str] = &["De", "Di", "Mac", "Mc", "h", "n", "t"];

/// Text facts, URLs, and unkeyed canonical tokens.
#[derive(Clone, Debug, Default)]
pub struct TextFacts {
    /// Raw HTTP(S) / `www.` URLs discovered in plain/visible text.
    pub text_urls: Vec<String>,
    /// Latin words with Cyrillic or Greek lookalikes among their letters.
    pub mixed_script_words: u16,
    /// The first word with a letter swapped for its lookalike, such as `cIaim`, `0nly` or `1OO`.
    pub disguised_word: Option<String>,
    /// Urgency phrase matches.
    pub urgency_hits: u16,
    /// Credential / seed-phrase / password lure matches.
    pub credential_hits: u16,
    /// Requests for a payment, gift cards or a change of bank details.
    pub payment_hits: u16,
    /// Whether a line on the state of a mailbox names the reader's own address.
    pub about_own_mailbox: bool,
    /// Count of extracted visible body words (before deduplication).
    pub body_word_count: u16,
    /// Ordered informative body unigram slots for sliding-window burst pooling.
    pub body_unigram_seq: Vec<u32>,
    /// Off-platform instant-messenger / phone harvesting (`WhatsApp`, `Telegram`, `WeChat`, `微信同号`).
    pub off_platform_contact: bool,
    /// Cryptocurrency address or ransom/transfer demand (`BTC`, `bc1q`, `USDT`).
    pub crypto_demand: bool,
    /// High-precision multi-term illicit/scam solicitation cluster (419, sextortion, casino, lottery, Rx-free pills, fake fapiao, predatory loan).
    pub scam_solicitation: bool,
    /// Body explicitly discloses an unlock password for an encrypted archive attachment.
    pub archive_password_hint: bool,
    /// Body instructs the reader to scan a QR code with a phone for authenticator/2FA/account access.
    pub qr_auth_lure: bool,
    /// Body contains explicit unsubscribe/opt-out prose (`unsubscribe`, `opt-out`, `退订`, `取消订阅`).
    pub has_unsubscribe_prose: bool,
    /// Deduplicated canonical token strings for salted CRDT online learning.
    pub online_tokens: Vec<String>,
    /// Slots of the words in the table of spam wording.
    pub word_slots: Vec<u32>,
}

/// Analyze subject and visible body text in full (immune to `-- ` line truncation and `|` Markdown table
/// stripping). `own_address` is the lowercase address the message was delivered to, or empty.
pub fn analyze_text(subject: &str, body: &str, own_address: &str) -> TextFacts {
    analyze_text_ignoring(subject, body, own_address, None)
}

/// Same as [`analyze_text`], skipping words matched by `ignore` when computing [`TextFacts::word_slots`].
pub fn analyze_text_ignoring(
    subject: &str,
    body: &str,
    own_address: &str,
    ignore: Option<&dyn Fn(&str) -> bool>,
) -> TextFacts {
    analyze_for_scoring(subject, body, own_address, ignore, true, None)
}

pub(crate) fn analyze_for_scoring(
    subject: &str,
    body: &str,
    own_address: &str,
    ignore: Option<&dyn Fn(&str) -> bool>,
    online: bool,
    category: Option<(&str, &mut Vec<u16>)>,
) -> TextFacts {
    let mut facts = TextFacts {
        // A link below the scanned part is still there to follow.
        text_urls: extract_urls(subject),
        ..TextFacts::default()
    };
    facts.text_urls.extend(extract_urls(body));

    let subj = truncate_utf8(subject, MAX_SUBJECT_BYTES);
    let body = truncate_utf8(body, MAX_BODY_BYTES);

    let clean_subj = normalize(subj);
    let clean_body = normalize(body);
    facts.mixed_script_words =
        count_homograph_words(&clean_subj).saturating_add(count_homograph_words(&clean_body));
    facts.disguised_word = disguised_word(&clean_subj).or_else(|| disguised_word(&clean_body));
    let norm_subj = collapse_spaced_single_cjk(lowercase_fast(&clean_subj));
    drop(clean_subj);
    let norm_body = collapse_spaced_single_cjk(lowercase_fast(&clean_body));
    drop(clean_body);

    let subject_hits = TEXT_PHRASES.scan(&norm_subj, true);
    let body_hits = TEXT_PHRASES.scan(&norm_body, true);
    let hits: [u128; 24] = std::array::from_fn(|i| subject_hits[i] | body_hits[i]);
    facts.urgency_hits = hits[0].count_ones() as u16;
    facts.credential_hits = hits[1].count_ones() as u16;
    facts.payment_hits = hits[2].count_ones() as u16;
    facts.about_own_mailbox = !own_address.is_empty()
        && norm_subj
            .lines()
            .chain(norm_body.lines())
            .any(|line| line.contains(own_address) && count_phrase_hits(line, MAILBOX_PHRASES) > 0);
    let [
        _,
        _,
        _,
        off_platform,
        coin,
        demand,
        advance,
        money,
        extortion,
        ransom,
        casino,
        bonus,
        lottery,
        prize,
        pharmacy,
        sale,
        invoice,
        invoice_terms,
        loan,
        loan_terms,
        archive,
        qr,
        auth,
        unsub_prose,
    ] = hits.map(|n| n != 0);
    facts.off_platform_contact =
        off_platform || invites_to_wechat(&norm_subj) || invites_to_wechat(&norm_body);
    facts.crypto_demand = coin && demand;
    facts.scam_solicitation = (advance && money)
        || (extortion && ransom)
        || (casino && bonus)
        || (lottery && prize)
        || (pharmacy && sale)
        || (invoice && invoice_terms)
        || (loan && loan_terms);
    facts.archive_password_hint = archive;
    facts.qr_auth_lure = qr && auth;
    facts.has_unsubscribe_prose = unsub_prose;

    use crate::prior::{body_unigram_slots_ignoring, word_slots_ignoring};
    let subject_words = tokenize_section(&norm_subj, 48);
    let body_words = tokenize_section(&norm_body, 512);
    if let Some((local, out)) = category {
        // Preserve the classifier's independent UTF-8 prefix boundary for long mail.
        *out = if body.len() <= crate::category::CATEGORY_BODY_BYTES {
            crate::category::slots_from_words(&subject_words, &body_words, local, ignore)
        } else if body.is_ascii() {
            crate::category::slots_from_words(
                &subject_words,
                &tokenize_section(&norm_body[..crate::category::CATEGORY_BODY_BYTES], 512),
                local,
                ignore,
            )
        } else {
            let prefix = truncate_utf8(body, crate::category::CATEGORY_BODY_BYTES);
            let norm = collapse_spaced_single_cjk(normalize(prefix).to_lowercase());
            crate::category::slots_from_words(
                &subject_words,
                &tokenize_section(&norm, 512),
                local,
                ignore,
            )
        };
    }
    facts.body_word_count = body_words.len().min(usize::from(u16::MAX)) as u16;
    facts.body_unigram_seq = body_unigram_slots_ignoring(&body_words, ignore);
    facts.word_slots = word_slots_ignoring(&subject_words, &body_words, ignore);
    if !online {
        return facts;
    }
    let mut online_tokens: Vec<String> =
        Vec::with_capacity(MAX_ONLINE_TOKENS.min(subject_words.len() + body_words.len()));
    for token in subject_words.into_iter().chain(body_words) {
        if online_tokens.len() >= MAX_ONLINE_TOKENS {
            break;
        }
        if !online_tokens.iter().any(|s| s == &token) {
            online_tokens.push(token.into_owned());
        }
    }
    facts.online_tokens = online_tokens;
    facts
}

/// Salted 64-bit FNV-1a + SplitMix64 avalanche hash for privacy-preserving CRDT online learner keys.
pub fn salted_hash64(salt: &[u8; 16], namespace: &str, key: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for slice in [
        salt.as_slice(),
        namespace.as_bytes(),
        &[0xff],
        key.as_bytes(),
    ] {
        for &b in slice {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Extract canonical NFKC + CJK-deobfuscated `(subject_words, body_words)` exactly as [`analyze_text`]
/// feeds them into [`crate::prior`].
pub fn tokenize_for_prior(subject: &str, body: &str) -> (Vec<String>, Vec<String>) {
    let subj = normalize(truncate_utf8(subject, MAX_SUBJECT_BYTES)).to_lowercase();
    let body = normalize(truncate_utf8(body, MAX_BODY_BYTES)).to_lowercase();
    let owned = |s: String, n| {
        tokenize_section(&collapse_spaced_single_cjk(s), n)
            .into_iter()
            .map(Cow::into_owned)
            .collect()
    };
    (owned(subj, 48), owned(body, 512))
}

fn tokenize_section(normalized_lower: &str, max_words: usize) -> Vec<Cow<'_, str>> {
    let mut words = Vec::with_capacity(max_words.min(normalized_lower.len() / 5 + 1).min(128));
    // Markdown `|` and whitespace/quotes split tokens cleanly without dropping table rows.
    for raw_chunk in normalized_lower.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '|' | '<' | '>' | '"' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';'
            )
    }) {
        if words.len() >= max_words {
            break;
        }
        let chunk = raw_chunk.trim_matches(['.', ':', '\'', '’', '-', '_', '!', '?']);
        // Every address is different, so it is not a word to learn.
        if chunk.is_empty() || is_url_token(chunk) || is_email_token(chunk) {
            continue;
        }
        collect_subwords(chunk, max_words, &mut words);
    }

    words
}

// Borrow common words and CJK n-grams directly from the normalized text.
fn collect_subwords<'a>(chunk: &'a str, max_words: usize, out: &mut Vec<Cow<'a, str>>) {
    let mut latin = None;
    let mut cjk = None;
    let flush_latin = |start: usize, end: usize, out: &mut Vec<Cow<'a, str>>| {
        let word = &chunk[start..end];
        let token = if word.len() > 30 {
            Cow::Borrowed("<long>")
        } else if word.bytes().any(|b| b.is_ascii_digit() && b != b'0') {
            Cow::Owned(
                word.chars()
                    .map(|ch| if ch.is_ascii_digit() { '0' } else { ch })
                    .collect(),
            )
        } else {
            Cow::Borrowed(word)
        };
        out.push(token);
    };
    let flush_cjk = |start: usize, end: usize, out: &mut Vec<Cow<'a, str>>| {
        let word = &chunk[start..end];
        let mut it = word
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(word.len()));
        let mut a = it.next().unwrap();
        let mut b = it.next().unwrap();
        let Some(mut c) = it.next() else {
            out.push(Cow::Borrowed(word));
            return;
        };
        loop {
            out.push(Cow::Borrowed(&word[a..c]));
            if out.len() >= max_words {
                break;
            }
            let Some(d) = it.next() else { break };
            out.push(Cow::Borrowed(&word[a..d]));
            if out.len() >= max_words {
                break;
            }
            (a, b, c) = (b, c, d);
        }
    };
    for (idx, ch) in chunk
        .char_indices()
        .chain(std::iter::once((chunk.len(), '\0')))
    {
        let east = is_cjk_char(ch);
        let west = !east
            && (ch.is_alphanumeric()
                || matches!(ch, '$' | '€' | '£' | '¥' | '%')
                || (latin.is_some() && matches!(ch, '\'' | '’' | '-' | '_')));
        if !west && let Some(start) = latin.take() {
            flush_latin(start, idx, out);
        }
        if !east && let Some(start) = cjk.take() {
            flush_cjk(start, idx, out);
        }
        if out.len() >= max_words {
            break;
        }
        if east {
            cjk.get_or_insert(idx);
        } else if west {
            latin.get_or_insert(idx);
        }
    }
}

static URL_PREFIXES: LazyLock<aho_corasick::AhoCorasick> = LazyLock::new(|| {
    aho_corasick::AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(["https://", "http://", "www."])
        .expect("static URL prefixes")
});

/// Every HTTP(S) and `www.` address written out in `text`, in order.
pub(crate) fn extract_urls(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let Some(m) = URL_PREFIXES.find(&bytes[i..]) else {
            break;
        };
        let start = i + m.start();
        let prefix_len = m.end() - m.start();
        let prev_byte = (start > 0).then(|| bytes[start - 1]);
        let valid_boundary = if prefix_len >= 7 {
            !prev_byte.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'-')
        } else {
            !prev_byte.is_some_and(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'/' | b'@')
            })
        };
        if !valid_boundary {
            i = start + 1;
            continue;
        }

        let after_prefix = start + prefix_len;
        let mut in_ipv6 = prefix_len >= 7 && bytes.get(after_prefix) == Some(&b'[');
        let non_cjk_host = text[after_prefix..]
            .chars()
            .next()
            .is_some_and(|c| !is_cjk_char(c));
        let mut end = after_prefix;
        for (rel, ch) in text[after_prefix..].char_indices() {
            let pos = after_prefix + rel;
            if rel == 0 && in_ipv6 && ch == '[' {
                end = pos + 1;
                continue;
            }
            if in_ipv6 && ch == ']' {
                in_ipv6 = false;
                end = pos + 1;
                continue;
            }
            if is_url_delimiter(ch) || (non_cjk_host && is_cjk_char(ch)) {
                break;
            }
            end = pos + ch.len_utf8();
        }

        let candidate = text[start..end].trim_end_matches(['.', ',', ';', ':', '!', '?']);
        if is_url_token(candidate) {
            out.push(candidate.to_owned());
            if out.len() >= 2_048 {
                break;
            }
        }
        i = end.max(after_prefix);
    }
    out
}

pub(crate) fn is_url_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || ch.is_control()
        || matches!(
            ch,
            '<' | '>'
                | '"'
                | '\''
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '|'
                | '`'
                | '【'
                | '】'
                | '（'
                | '）'
                | '《'
                | '》'
                | '「'
                | '」'
                | '『'
                | '』'
                | '〈'
                | '〉'
                | '〔'
                | '〕'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '，'
                | '。'
                | '：'
                | '；'
                | '！'
                | '？'
                | '、'
        )
}

fn is_url_token(s: &str) -> bool {
    s.len() >= 7
        && (starts_ignore_case(s, "http://")
            || starts_ignore_case(s, "https://")
            || starts_ignore_case(s, "www."))
}

fn is_email_token(s: &str) -> bool {
    if let Some((l, d)) = s.rsplit_once('@') {
        !l.is_empty() && l.len() <= 64 && d.len() >= 3 && d.contains('.')
    } else {
        false
    }
}

/// How many of `phrases` occur, each starting a word: `locked` is not in `unlocked`.
fn count_phrase_hits(haystack_lower: &str, phrases: &[&str]) -> u16 {
    let occurs = |phrase: &str| has_word_prefix(haystack_lower, phrase);
    phrases.iter().filter(|phrase| occurs(phrase)).count() as u16
}

fn has_word_prefix(haystack_lower: &str, phrase: &str) -> bool {
    haystack_lower.match_indices(phrase).any(|(at, _)| {
        !phrase.as_bytes()[0].is_ascii_alphabetic()
            || at == 0
            || !haystack_lower.as_bytes()[at - 1].is_ascii_alphabetic()
    })
}

/// True if `lower` asks to add someone on WeChat by its short names `微` and `V` (`加微咨询`, `加V：abc123`).
/// The same letters occur in `参加VIP活动`, `增加v4支持` and `添加微软账号`, so an account name or a word of
/// invitation has to follow.
fn invites_to_wechat(lower: &str) -> bool {
    const INVITATIONS: &[&str] = &[
        "咨询", "详聊", "详询", "详谈", "了解", "领取", "私聊", "好友", "进群", "入群", "获取",
        "免费", "联系", "办理",
    ];
    lower.match_indices('加').any(|(at, add)| {
        if lower[..at].ends_with(['参', '增', '追', '附']) {
            return false;
        }
        let rest = &lower[at + add.len()..];
        let (after, short) = if let Some(after) = rest.strip_prefix('微') {
            (after, false)
        } else if let Some(after) = rest.strip_prefix("vx").or_else(|| rest.strip_prefix('v')) {
            (after, true)
        } else {
            return false;
        };
        let account = after.trim_start_matches([' ', ':', '：', '+', '号']);
        let length = |part: fn(&u8) -> bool| account.bytes().take_while(part).count();
        let ends = match after.chars().next() {
            None => true,
            Some(c) if short => matches!(c, ',' | ';' | '!' | '。' | '、' | '~' | '\n'),
            Some(c) => !c.is_alphanumeric(),
        };
        ends || INVITATIONS.iter().any(|word| account.starts_with(word))
            || length(u8::is_ascii_digit) >= 5
            || ((!short || account.len() < after.len())
                && length(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')) >= 5)
    })
}

static TEXT_PHRASES: LazyLock<PhraseIndex<24>> = LazyLock::new(|| {
    PhraseIndex::new([
        URGENCY_PHRASES,
        CREDENTIAL_PHRASES,
        PAYMENT_PHRASES,
        // off_platform
        &[
            "whatsapp:",
            "whatsapp :",
            "whatsapp +",
            "telegram:",
            "telegram :",
            "telegram @",
            "wechat:",
            "wechat :",
            "wa.me/",
            "t.me/",
            "微信同号",
            "加微信",
            "微信号",
            "加v信",
        ],
        // coin
        &["btc", "bitcoin", "usdt", "trc20", "bc1q", "monero", "xmr"],
        // demand
        &[
            "send ",
            "transfer ",
            "wallet",
            "recorded you",
            "your camera",
            "webcam",
            "within 48 hours",
            "within 24 hours",
            "ransom",
        ],
        // advance
        &[
            "next of kin",
            "late client",
            "deceased client",
            "unclaimed fund",
            "transfer the fund",
            "sales of crude oil",
        ],
        // money
        &[
            "million",
            "usd",
            "% of the",
            "attorney",
            "barrister",
            "beneficiary",
            "consent to present you",
        ],
        // extortion
        &[
            "recorded you",
            "access to your camera",
            "your webcam",
            "compromised your device",
        ],
        // ransom
        &[
            "btc",
            "bitcoin",
            "bc1q",
            "your contacts",
            "get the video",
            "within 48 hours",
            "within 24 hours",
            "ransom",
        ],
        // casino
        &[
            "free spins",
            "casino bonus",
            "deposit bonus",
            "no deposit bonus",
        ],
        // bonus
        &["casino", "slot machine", "deposit $", "play now", "jackpot"],
        // lottery
        &[
            "you won $",
            "you have won $",
            "congratulations winner",
            "selected as a winner",
        ],
        // prize
        &["claim", "cash prize", "prize", "winner", "million"],
        // pharmacy
        &["viagra", "cialis", "levitra", "sildenafil", "tadalafil"],
        // sale
        &[
            "no prescription",
            "without prescription",
            "per pill",
            "discreet shipping",
            "cheap ",
        ],
        // invoice
        &["代开发票", "代开各类", "代开增值", "代开普票", "代开专票"],
        // invoice_terms
        &["税点", "验证后付款", "保真", "微信同号", "点数优惠"],
        // loan
        &["无抵押", "免担保", "黑户可贷", "凭身份证贷"],
        // loan_terms
        &["当天放款", "极速放款", "放款", "秒批", "下款"],
        // archive
        &[
            "archive password",
            "zip password",
            "file password",
            "attachment password",
            "password is ",
            "password: ",
            "passcode is ",
            "passcode: ",
            "解压密码",
            "压缩包密码",
            "打开密码",
            "文件密码",
            "パスワード:",
            "パスワード：",
            "パスワードは",
        ],
        // qr
        &[
            "scan the code",
            "scan this code",
            "scan the qr",
            "scan qr",
            "qr code",
            "with your phone",
            "camera to scan",
            "扫码",
            "扫描二维码",
            "识别二维码",
            "手机扫描",
            "qrコード",
        ],
        // auth
        &[
            "authenticator",
            "2fa",
            "mfa",
            "two-factor",
            "multi-factor",
            "keep access",
            "lose access",
            "account access",
            "re-authenticate",
            "verify your",
            "身份验证",
            "双重验证",
            "验证器",
            "账号权限",
        ],
        // unsubscribe_prose
        &["unsubscribe", "opt-out", "opt out", "退订", "取消订阅"],
    ])
});

/// Count the Latin words of `text`, as [`normalize`] leaves it, in which Cyrillic or Greek letters pose
/// as Latin ones (`pаypal`). A Latin stem with a Cyrillic ending (`PDFку`), a compound (`СмартTV`) and a
/// Greek symbol (`TNFα`) are ordinary writing.
pub(crate) fn count_homograph_words(text: &str) -> u16 {
    if text.is_ascii() {
        return 0;
    }
    text.split(|c: char| !c.is_alphabetic())
        .filter(|word| !word.is_ascii() && is_homograph(word))
        .count()
        .try_into()
        .unwrap_or(u16::MAX)
}

/// True if a run of twins stands between Latin letters, or opens the word before a lowercase one.
fn is_homograph(word: &str) -> bool {
    let mut previous: Option<char> = None;
    // The letter before the run of twins being read, if any.
    let mut run: Option<Option<char>> = None;
    for ch in word.chars() {
        if is_latin_twin(ch) {
            run.get_or_insert(previous);
        } else if let Some(before) = run.take()
            && match before {
                Some(before) => before.is_ascii_alphabetic() && ch.is_ascii_alphabetic(),
                None => ch.is_ascii_lowercase(),
            }
        {
            return true;
        }
        previous = Some(ch);
    }
    false
}

/// The first word of `text` that swaps a letter for its lookalike to get past filters.
pub(crate) fn disguised_word(text: &str) -> Option<String> {
    // Fast pre-check: `is_disguised` only ever matches ASCII words containing `'I'` or a digit.
    if !text.bytes().any(|b| b == b'I' || b.is_ascii_digit()) {
        return None;
    }
    text.split_whitespace()
        .filter(|chunk| {
            chunk.bytes().any(|b| b == b'I' || b.is_ascii_digit())
                && !chunk.contains("://")
                && !chunk.contains("www.")
                && !chunk.contains('@')
        })
        .flat_map(|chunk| chunk.split(|c: char| !c.is_alphanumeric() || is_cjk_char(c)))
        .find(|word| is_disguised(word))
        .map(str::to_owned)
}

/// Code is full of names like `RemoteIp`, `groupId` and `newInstance`, but what begins with the capital
/// `I` in them never goes on with a vowel. In `deIivery` and `OnIy` a vowel follows the missing `l`.
fn is_disguised(word: &str) -> bool {
    let bytes = word.as_bytes();
    if !word.is_ascii() || !(3..=30).contains(&bytes.len()) {
        return false;
    }
    if bytes[0].is_ascii_digit() {
        let letters_o = bytes.iter().filter(|&&b| b == b'O').count();
        return (letters_o >= 2 && bytes.iter().all(|&b| b.is_ascii_digit() || b == b'O'))
            || (bytes[0] == b'0'
                && ONSETS_AFTER_O.contains(&&word[1..3])
                && bytes.len() >= 4
                && bytes[1..].iter().all(u8::is_ascii_lowercase));
    }
    bytes.len() >= 4
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b == b'I')
        && word.match_indices('I').any(|(at, _)| {
            word[..at].ends_with(|c: char| c.is_ascii_lowercase())
                && match bytes.get(at + 1) {
                    Some(b'i' | b'y') => true,
                    Some(b'a' | b'e' | b'u') => !PREFIXES_BEFORE_I.contains(&&word[..at]),
                    _ => false,
                }
        })
}

/// Rejoin runs of isolated single CJK characters split by spaces or inline decorative separators
/// (`"代·开·发·票"`, `"加 微 信 领 取"`) without merging normal multi-character CJK/Kana words (`"山田 太郎"`).
fn collapse_spaced_single_cjk(input: String) -> String {
    if input.is_ascii() || !input.chars().any(is_cjk_char) {
        return input;
    }
    let is_inline_sep = |c: char| {
        matches!(
            c,
            ' ' | '\t' | '·' | '•' | '‧' | '-' | '_' | '*' | '~' | '/'
        )
    };
    // Inspect at most two separators and the following character. Allocate
    // only when the first genuine split is found.
    let mut rest = input.char_indices();
    let mut was_cjk = false;
    let mut output = String::new();
    let mut start = 0;
    while let Some((idx, ch)) = rest.next() {
        let isolated = is_cjk_char(ch) && !was_cjk;
        was_cjk = is_cjk_char(ch);
        if !isolated {
            continue;
        }
        let mut look = rest.clone();
        let Some((_, first)) = look.next() else { break };
        if !is_inline_sep(first) {
            continue;
        }
        let Some((mut pos, mut next)) = look.next() else {
            break;
        };
        if is_inline_sep(next) {
            let Some(pair) = look.next() else { break };
            (pos, next) = pair;
        }
        if is_cjk_char(next) && look.next().is_none_or(|(_, c)| !is_cjk_char(c)) {
            output.push_str(&input[start..idx + ch.len_utf8()]);
            start = pos;
        }
    }
    if start == 0 {
        input
    } else {
        output.push_str(&input[start..]);
        output
    }
}

pub(crate) fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3005..=0x3007 | 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
    )
}

pub(crate) fn lowercase_fast(s: &str) -> String {
    if s.is_ascii() {
        s.to_ascii_lowercase()
    } else {
        s.to_lowercase()
    }
}

pub(crate) fn normalize(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        ComposingNormalizerBorrowed::new_nfkc()
            .normalize(text)
            .chars()
            .filter(|c| !is_invisible_char(*c))
            .collect(),
    )
}

pub(crate) fn starts_ignore_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

pub(crate) fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Extract normalized sender display-name tokens (`fn:<word>`) for `DMG5` metadata slots.
pub fn extract_display_name_words(display_name: &str) -> Vec<String> {
    let clean_name =
        collapse_spaced_single_cjk(normalize(truncate_utf8(display_name, 256)).to_lowercase());
    tokenize_section(&clean_name, 12)
        .into_iter()
        .map(Cow::into_owned)
        .collect()
}
