//! TR39-inspired visual homograph skeleton, typosquat / cousin-domain BEC detection,
//! and protected brand impersonation table (covering global, Chinese, Web3, and dMsg brands).

use crate::links::{
    ParsedSender, is_cheap_promo_gtld, is_country_site, is_exact_freemail_domain,
    is_free_cloud_host, is_high_abuse_gtld, is_well_known_domain, registrable_domain,
};
use crate::text::{is_cjk_char, normalize};
use icu_normalizer::DecomposingNormalizerBorrowed;
use std::collections::HashSet;
use std::sync::LazyLock;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Protected brand entry: canonical brand display name, matching keywords in display names,
/// and the brand's official registrable domains.
pub struct ProtectedBrand {
    /// Human-readable brand label.
    pub label: &'static str,
    /// Lowercase names the brand goes by, without spaces.
    pub tokens: &'static [&'static str],
    /// Official registrable domains authorized to claim this brand. `amazon.*` stands for the
    /// brand's country sites (`amazon.es`, `amazon.com.mx`). Sites that hold its customers' pages and
    /// files (`sharepoint.com`) do not belong here.
    pub domains: &'static [&'static str],
}

impl ProtectedBrand {
    /// True if `registrable` is one of the brand's own domains.
    pub fn owns(&self, registrable: &str) -> bool {
        self.domains
            .iter()
            .any(|&domain| match domain.strip_suffix(".*") {
                Some(name) => is_country_site(registrable, name),
                None => domain == registrable,
            })
    }

    /// True if a display name, split into [`name_words`], presents its sender at `registrable` as this
    /// brand.
    fn is_named_by(&self, words: &[String], registrable: &str) -> bool {
        self.tokens.iter().any(|&token| {
            if !token.is_ascii() {
                return words.concat().contains(token);
            }
            (0..words.len()).any(|start| {
                spells(&words[start..], token)
                    && !(EVERYDAY_NAMES.contains(&token) && is_namesake(words, start, registrable))
            }) || words.iter().any(|word| has_bait_affix(word, token))
        })
    }
}

/// Brand names that are ordinary words too, so other people and companies carry them.
const EVERYDAY_NAMES: &[&str] = &["amazon", "apple", "stripe"];

/// Words that go with a brand name when someone writes as the brand, besides [`BAIT_AFFIXES`].
const COMPANY_WORDS: &[&str] = &[
    "app",
    "business",
    "card",
    "care",
    "center",
    "centre",
    "client",
    "cliente",
    "clientes",
    "clients",
    "compte",
    "conta",
    "cuenta",
    "customer",
    "customers",
    "delivery",
    "department",
    "developer",
    "fraud",
    "from",
    "gift",
    "important",
    "info",
    "konto",
    "kundenservice",
    "locked",
    "member",
    "membership",
    "music",
    "noreply",
    "notification",
    "notifications",
    "official",
    "order",
    "orders",
    "prime",
    "refund",
    "refunds",
    "reply",
    "return",
    "returns",
    "reward",
    "rewards",
    "securite",
    "seguridad",
    "seller",
    "servicio",
    "shipping",
    "shop",
    "sicherheit",
    "store",
    "subscription",
    "suspended",
    "sécurité",
    "urgent",
    "warning",
    "your",
];

/// True if the everyday word at `start` belongs to another name. It does behind other ordinary words
/// (`Fiona Apple`, `Big Apple Circus`). In front (`Amazon Watch`, `Apple Chen`) the domain has to bear the
/// whole name as well (`amazonwatch.org`). Throwaway domains never qualify as namesakes.
fn is_namesake(words: &[String], start: usize, registrable: &str) -> bool {
    if is_throwaway_site(registrable) {
        return false;
    }
    let mut others = words
        .iter()
        .enumerate()
        .filter(|&(at, _)| at != start)
        .map(|(_, word)| word.as_str())
        .peekable();
    if others.peek().is_none()
        || others.any(|word| {
            // `Amazon.es`, `Apple Inc`, `My Apple`
            word.chars().count() < 3
                || matches!(word, "com" | "inc" | "ltd" | "llc" | "via")
                || word.chars().any(is_cjk_char)
                || BAIT_AFFIXES.binary_search(&word).is_ok()
                || COMPANY_WORDS.binary_search(&word).is_ok()
        })
    {
        return false;
    }
    start > 0 || primary_domain_label(registrable).replace('-', "") == words.concat()
}

/// True for a domain that anyone gets for nothing or next to nothing: a page on a free host, or a name under
/// a TLD known for abuse and bulk mail.
fn is_throwaway_site(registrable: &str) -> bool {
    is_high_abuse_gtld(registrable)
        || is_cheap_promo_gtld(registrable)
        || is_free_cloud_host(registrable)
}

/// The brand whose whole domain a host puts in front of its own (`www.paypal.com.account-check.top`), so that
/// a narrow screen shows only that part. Proxies and content networks build hosts the same way
/// (`outlook.office.com.mcas.ms`), but under domains that are neither throwaway nor bait.
pub(crate) fn brand_before_domain(host: &str, registrable: &str) -> Option<&'static str> {
    let front = host.strip_suffix(registrable)?.strip_suffix('.')?;
    if !front.contains('.')
        || is_brand_domain(registrable)
        || !(is_throwaway_site(registrable)
            || primary_domain_label(registrable)
                .split('-')
                .any(|part| BAIT_AFFIXES.binary_search(&part).is_ok()))
    {
        return None;
    }
    let labels: Vec<&str> = front.split('.').collect();
    let shown = (0..labels.len())
        .flat_map(|start| [start + 2, start + 3].map(|end| labels.get(start..end)))
        .flatten()
        .filter(|domain| domain[0].len() >= 2)
        .map(|domain| domain.join("."))
        .find(|domain| is_brand_domain(domain))?;
    PROTECTED_BRANDS
        .iter()
        .find(|brand| brand.owns(&shown))
        .map(|brand| brand.label)
}

/// Curated high-value impersonation targets across finance, cloud/dev, Chinese platforms, Web3, and dMsg.
pub const PROTECTED_BRANDS: &[ProtectedBrand] = &[
    ProtectedBrand {
        label: "dMsg",
        tokens: &["dmsg"],
        domains: &["dmsg.net", "dmsg.io"],
    },
    ProtectedBrand {
        label: "PayPal",
        tokens: &["paypal"],
        domains: &[
            "paypal.com",
            "paypal.*",
            "paypal.me",
            "paypal-communication.com",
            "paypalcredit.com",
        ],
    },
    ProtectedBrand {
        label: "Apple",
        tokens: &["apple", "icloud"],
        domains: &[
            "apple.com",
            "apple.com.cn",
            "appleid.com",
            "icloud.com",
            "icloud.com.cn",
            "itunes.com",
        ],
    },
    ProtectedBrand {
        label: "Microsoft",
        tokens: &["microsoft", "office365", "onedrive"],
        domains: &[
            "microsoft.com",
            "microsoftonline.com",
            "microsoft365.com",
            "office.com",
            "office365.com",
            "live.com",
            "outlook.com",
            "onedrive.com",
            "sharepointonline.com",
            "windows.com",
            "azure.com",
            "aka.ms",
        ],
    },
    ProtectedBrand {
        label: "Google",
        tokens: &["google"],
        domains: &[
            "google.com",
            "google.*",
            "googlegroups.com",
            "withgoogle.com",
            "youtube.com",
            "android.com",
            "g.co",
            "youtu.be",
        ],
    },
    ProtectedBrand {
        label: "GitHub",
        tokens: &["github"],
        domains: &["github.com", "github.io", "githubusercontent.com"],
    },
    ProtectedBrand {
        label: "GitLab",
        tokens: &["gitlab"],
        domains: &["gitlab.com"],
    },
    ProtectedBrand {
        label: "Cloudflare",
        tokens: &["cloudflare"],
        domains: &["cloudflare.com"],
    },
    ProtectedBrand {
        label: "Amazon",
        tokens: &["amazon", "aws"],
        domains: &[
            "amazon.com",
            "amazon.*",
            "amazonaws.com",
            "amazonpay.com",
            "a.co",
            "amzn.to",
        ],
    },
    ProtectedBrand {
        label: "Stripe",
        tokens: &["stripe"],
        domains: &["stripe.com"],
    },
    ProtectedBrand {
        label: "DocuSign",
        tokens: &["docusign"],
        domains: &["docusign.com", "docusign.net"],
    },
    ProtectedBrand {
        label: "Dropbox",
        tokens: &["dropbox"],
        domains: &["dropbox.com", "dropboxmail.com"],
    },
    ProtectedBrand {
        label: "Chase",
        tokens: &["jpmorganchase", "chasebank"],
        domains: &["chase.com", "jpmorgan.com"],
    },
    ProtectedBrand {
        label: "Bank of America",
        tokens: &["bankofamerica"],
        domains: &["bankofamerica.com"],
    },
    ProtectedBrand {
        label: "Wells Fargo",
        tokens: &["wellsfargo"],
        domains: &["wellsfargo.com", "wellsfargoemail.com"],
    },
    ProtectedBrand {
        label: "Citibank",
        tokens: &["citibank"],
        domains: &["citi.com", "citibank.com", "citibank.*"],
    },
    ProtectedBrand {
        label: "HSBC",
        tokens: &["hsbc"],
        domains: &["hsbc.com", "hsbc.*"],
    },
    ProtectedBrand {
        label: "DHL",
        tokens: &["dhl"],
        domains: &["dhl.com", "dhl.*"],
    },
    ProtectedBrand {
        label: "FedEx",
        tokens: &["fedex"],
        domains: &["fedex.com"],
    },
    ProtectedBrand {
        label: "USPS",
        tokens: &["usps"],
        domains: &["usps.com"],
    },
    ProtectedBrand {
        label: "Royal Mail",
        tokens: &["royalmail"],
        domains: &["royalmail.com"],
    },
    ProtectedBrand {
        label: "bpost",
        tokens: &["bpost"],
        domains: &["bpost.be", "bpost.cloud"],
    },
    ProtectedBrand {
        label: "PostNL",
        tokens: &["postnl"],
        domains: &["postnl.nl", "postnl.be"],
    },
    ProtectedBrand {
        label: "Colissimo",
        tokens: &["colissimo", "chronopost"],
        domains: &["colissimo.fr", "chronopost.fr", "laposte.fr", "laposte.net"],
    },
    ProtectedBrand {
        label: "Evri",
        tokens: &["evri"],
        domains: &["evri.com"],
    },
    ProtectedBrand {
        label: "SF Express",
        tokens: &["sfexpress", "顺丰速运"],
        domains: &["sf-express.com"],
    },
    ProtectedBrand {
        label: "MetaMask",
        tokens: &["metamask"],
        domains: &["metamask.io"],
    },
    ProtectedBrand {
        label: "Coinbase",
        tokens: &["coinbase"],
        domains: &["coinbase.com"],
    },
    ProtectedBrand {
        label: "Binance",
        tokens: &["binance"],
        domains: &["binance.com", "binance.us"],
    },
    ProtectedBrand {
        label: "OKX",
        tokens: &["okx"],
        domains: &["okx.com"],
    },
    ProtectedBrand {
        label: "Ledger",
        tokens: &["ledgerwallet", "ledgerlive"],
        domains: &["ledger.com"],
    },
    ProtectedBrand {
        label: "Trezor",
        tokens: &["trezor"],
        domains: &["trezor.io"],
    },
    ProtectedBrand {
        label: "Alipay",
        tokens: &["alipay", "支付宝"],
        domains: &["alipay.com", "antgroup.com"],
    },
    ProtectedBrand {
        label: "WeChat",
        tokens: &["wechat", "微信支付", "微信安全"],
        domains: &["wechat.com", "qq.com", "tencent.com"],
    },
    ProtectedBrand {
        label: "ICBC",
        tokens: &["icbc", "工商银行"],
        domains: &["icbc.com.cn"],
    },
    ProtectedBrand {
        label: "CMB",
        tokens: &["cmbchina", "招商银行"],
        domains: &["cmbchina.com"],
    },
    ProtectedBrand {
        label: "OpenAI",
        tokens: &["openai", "chatgpt"],
        domains: &["openai.com", "chatgpt.com"],
    },
    ProtectedBrand {
        label: "Anthropic",
        tokens: &["anthropic"],
        domains: &["anthropic.com", "claude.ai", "claude.com"],
    },
];

/// Names a protected brand's own domains go by, each with the brand it belongs to.
static BRAND_NAMES: LazyLock<Vec<(&'static str, DomainLook)>> = LazyLock::new(|| {
    let mut names: Vec<(&str, DomainLook)> = Vec::new();
    for brand in PROTECTED_BRANDS {
        for domain in brand.domains {
            if !names
                .iter()
                .any(|(_, look)| look.name() == primary_domain_label(domain))
            {
                names.push((brand.label, DomainLook::new(domain)));
            }
        }
    }
    names
});

const BAIT_AFFIXES: &[&str] = &[
    "account",
    "accounts",
    "alert",
    "alerts",
    "auth",
    "billing",
    "claim",
    "confirm",
    "connect",
    "finance",
    "help",
    "helpdesk",
    "id",
    "invoice",
    "invoices",
    "live",
    "login",
    "mail",
    "notice",
    "online",
    "pay",
    "payment",
    "payments",
    "portal",
    "recover",
    "recovery",
    "restore",
    "secure",
    "security",
    "service",
    "signin",
    "sso",
    "support",
    "sync",
    "team",
    "update",
    "validate",
    "verification",
    "verify",
    "wallet",
];

/// Extract the primary tenant/organization label from a registrable domain
/// (e.g. `acme.com` -> `acme`, `acme.com.cn` -> `acme`, `metamask-sync.pages.dev` -> `metamask-sync`).
pub fn primary_domain_label(reg_domain: &str) -> &str {
    reg_domain.split('.').next().unwrap_or(reg_domain)
}

/// Convert a domain label into a canonical visual homograph skeleton:
/// 1. Decode IDN Punycode (`xn--...`) to Unicode;
/// 2. Apply NFKD normalization and lowercase;
/// 3. Strip accents, hyphens and zero-width characters;
/// 4. Fold Cyrillic/Greek/Latin visual confusables (`0->o`, `1/i/I->l`, `rn->m`, `vv->w`, `cl->d`).
pub fn visual_skeleton(raw_label: &str) -> String {
    // Fast path for plain ASCII labels without Punycode (`xn--`): IDNA and NFKD are no-ops.
    if raw_label.is_ascii()
        && !raw_label
            .as_bytes()
            .windows(4)
            .any(|w| w.eq_ignore_ascii_case(b"xn--"))
    {
        let mut mapped = String::with_capacity(raw_label.len());
        for b in raw_label.bytes() {
            if matches!(b, b'-' | b'_' | b'.') {
                continue;
            }
            let c = match b.to_ascii_lowercase() {
                b'0' => 'o',
                b'1' | b'i' | b'l' | b'|' => 'l',
                other => other as char,
            };
            mapped.push(c);
        }
        return collapse_multichar_confusables(&mapped);
    }
    let (decoded, _) = idna::domain_to_unicode(raw_label);
    let nfkd = DecomposingNormalizerBorrowed::new_nfkd().normalize(&decoded);
    let mut mapped = String::with_capacity(nfkd.len());
    for ch in nfkd.chars() {
        let accent = ('\u{0300}'..='\u{036F}').contains(&ch);
        if accent || matches!(ch, '-' | '_' | '.') || is_invisible_char(ch) {
            continue;
        }
        for c in ch.to_lowercase() {
            mapped.push(fold_confusable_char(c));
        }
    }
    collapse_multichar_confusables(&mapped)
}

/// True if `ch` is a zero-width, bidi-override, or invisible format character.
pub fn is_invisible_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x00AD
            | 0x034F
            | 0x061C
            | 0x115F..=0x1160
            | 0x17B4..=0x17B5
            | 0x180B..=0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0x3164
            | 0xFE00..=0xFE0F
            | 0xFEFF
            | 0xFFA0
    )
}

/// True if `ch` is a Cyrillic or Greek letter drawn like a Latin one. Those that merely resemble one,
/// such as `к` and `α`, are not here.
pub(crate) fn is_latin_twin(ch: char) -> bool {
    matches!(
        ch,
        'а' | 'е'
            | 'о'
            | 'р'
            | 'с'
            | 'у'
            | 'х'
            | 'ѕ'
            | 'і'
            | 'ј'
            | 'һ'
            | 'ӏ'
            | 'ԁ'
            | 'ԛ'
            | 'ԝ'
            | 'А'
            | 'В'
            | 'Е'
            | 'К'
            | 'М'
            | 'Н'
            | 'О'
            | 'Р'
            | 'С'
            | 'Т'
            | 'У'
            | 'Х'
            | 'Ѕ'
            | 'І'
            | 'Ј'
            | 'Ӏ'
            | 'Ԛ'
            | 'Ԝ'
            | 'ν'
            | 'ο'
            | 'Α'
            | 'Β'
            | 'Ε'
            | 'Ζ'
            | 'Η'
            | 'Ι'
            | 'Κ'
            | 'Μ'
            | 'Ν'
            | 'Ο'
            | 'Ρ'
            | 'Τ'
            | 'Υ'
            | 'Χ'
    )
}

/// True if an internationalized host can be taken for a Latin one: a name that mixes Latin letters with
/// Cyrillic or Greek ones, or one of lookalikes alone under a Latin TLD (`аррӏе.com`).
pub(crate) fn passes_for_latin(host: &str) -> bool {
    let (host, _) = idna::domain_to_unicode(host);
    let latin_tld = host.rsplit('.').next().is_some_and(str::is_ascii);
    host.split('.').any(|label| {
        let latin = label.chars().any(|c| c.is_ascii_alphabetic());
        let twins = label.chars().any(is_latin_twin);
        let foreign = label
            .chars()
            .any(|c| ('\u{0370}'..='\u{052F}').contains(&c));
        (latin && foreign)
            || (latin_tld && twins && label.chars().all(|c| c.is_ascii() || is_latin_twin(c)))
    })
}

fn fold_confusable_char(c: char) -> char {
    match c {
        '0' | 'о' | 'ο' | 'օ' | 'ӧ' | 'ө' | 'ø' => 'o',
        '1' | 'i' | 'l' | '|' | 'ı' | 'ł' | 'і' | 'ї' | 'ӏ' | 'ι' | 'ℓ' => 'l',
        'а' | 'ɑ' | 'α' => 'a',
        'в' | 'β' => 'b',
        'с' | 'ϲ' => 'c',
        'е' | 'є' | 'ε' => 'e',
        'һ' | 'ħ' => 'h',
        'ј' => 'j',
        'к' | 'κ' => 'k',
        'м' => 'm',
        'н' | 'η' => 'n',
        'р' | 'ρ' => 'p',
        'ѕ' => 's',
        'т' | 'τ' | 'ŧ' => 't',
        'у' | 'υ' | 'ү' => 'y',
        'х' | 'χ' => 'x',
        'ɡ' => 'g',
        'ԁ' | 'đ' => 'd',
        'ԛ' => 'q',
        'ԝ' => 'w',
        'ᴢ' | 'ζ' => 'z',
        other => other,
    }
}

fn collapse_multichar_confusables(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() {
            match (bytes[i], bytes[i + 1]) {
                (b'r', b'n') => {
                    out.push('m');
                    i += 2;
                    continue;
                }
                (b'v', b'v') => {
                    out.push('w');
                    i += 2;
                    continue;
                }
                (b'c', b'l') => {
                    out.push('d');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        let ch = s[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// A registrable domain with the skeleton of its name, computed once for any number of comparisons.
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DomainLook {
    domain: String,
    skeleton: String,
    /// A public mailbox provider, trusted sender or brand domain is itself and imitates nobody.
    genuine: bool,
}

impl DomainLook {
    /// Take the registrable part of `domain`.
    pub fn new(domain: &str) -> Self {
        let domain = registrable_domain(domain);
        Self {
            skeleton: visual_skeleton(primary_domain_label(&domain)),
            genuine: is_well_known_domain(&domain) || is_brand_domain(&domain),
            domain,
        }
    }

    /// The registrable domain.
    pub fn domain(&self) -> &str {
        &self.domain
    }

    /// Precomputed visual skeleton of the primary domain label.
    pub(crate) fn skeleton(&self) -> &str {
        &self.skeleton
    }

    /// True if this domain is a well-known provider or brand domain that imitates nobody.
    pub(crate) fn is_genuine(&self) -> bool {
        self.genuine
    }

    /// True if this domain could pass for `target`: the same name to the eye (`paypa1.com`), a slip of
    /// the keyboard away (`paypall.com`), or the name with a bait word attached (`acme-billing.com`).
    pub fn imitates(&self, target: &Self) -> bool {
        let (name, real) = (self.name(), target.name());
        if self.genuine || name == real || real.len() < 4 {
            return false;
        }
        (self.skeleton.len() >= 4 && self.skeleton == target.skeleton)
            || is_misspelled(name.as_bytes(), real.as_bytes())
            || has_bait_affix(name, real)
    }

    /// The protected brand this domain could pass for (e.g. `metamask-sync.pages.dev`), or whose very name
    /// it takes where that costs nothing (`metamask.pages.dev`, `paypal.top`). Elsewhere the same name may
    /// well be another company's.
    pub fn imitated_brand(&self) -> Option<&'static str> {
        if self.genuine {
            return None;
        }
        BRAND_NAMES
            .iter()
            .find(|(_, name)| self.imitates(name))
            .map(|(brand, _)| *brand)
            .or_else(|| {
                // Org-bound documentation hosts (`google.github.io`, `apple.github.io`, etc.)
                // belong to the matching GitHub/GitLab organizations rather than random squatters;
                // bait variants (`metamask-sync.github.io`) and login lures are still caught elsewhere.
                let org_pages =
                    self.domain.ends_with(".github.io") || self.domain.ends_with(".gitlab.io");
                PROTECTED_BRANDS
                    .iter()
                    .find(|brand| brand.tokens.contains(&self.name()))
                    .filter(|_| !org_pages && is_throwaway_site(&self.domain))
                    .map(|brand| brand.label)
            })
    }

    pub(crate) fn name(&self) -> &str {
        primary_domain_label(&self.domain)
    }
}

/// Visit every name of four letters or more that `name` holds with nothing but bait words around it, so each
/// can be looked up among known names. These are the names for which [`has_bait_affix`] is true.
pub(crate) fn visit_bait_bases<'a>(name: &'a str, mut visit: impl FnMut(&'a str)) {
    for (at, _) in name.char_indices().skip(1) {
        let (front, back) = name.split_at(at);
        if front.len() >= 4 && is_all_bait(back) {
            visit(front);
        }
        if back.len() >= 4 && is_all_bait(front) {
            visit(back);
        }
    }
}

/// Check whether `candidate` could pass for `target`. See [`DomainLook::imitates`].
pub fn is_lookalike_domain(candidate: &str, target: &str) -> bool {
    DomainLook::new(candidate).imitates(&DomainLook::new(target))
}

/// True if `name` is `real` with nothing but bait words in front of or behind it.
pub(crate) fn has_bait_affix(name: &str, real: &str) -> bool {
    name.strip_prefix(real).is_some_and(is_all_bait)
        || name.strip_suffix(real).is_some_and(is_all_bait)
}

/// True if `rest`, what a name has besides a known one, is bait words and hyphens only.
fn is_all_bait(rest: &str) -> bool {
    let rest = rest.trim_matches('-');
    !rest.is_empty()
        && rest
            .split('-')
            .all(|part| BAIT_AFFIXES.binary_search(&part).is_ok())
}

/// True if `name` is `real` with two neighbouring letters swapped or a letter doubled or halved. From
/// eight letters on, any one different, extra or missing letter counts. Shorter names that close are
/// too often other companies (`strike` and `stripe`, `finance` and `binance`).
pub(crate) fn is_misspelled(name: &[u8], real: &[u8]) -> bool {
    if real.len() < 5 {
        return false;
    }
    let start = name.iter().zip(real).take_while(|(a, b)| a == b).count();
    let (a, b) = (&name[start..], &real[start..]);
    let end = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    match (&a[..a.len() - end], &b[..b.len() - end]) {
        ([x, y], [p, q]) => x == q && y == p,
        ([x], []) | ([], [x]) => real.len() >= 8 || (start > 0 && real[start - 1] == *x),
        ([_], [_]) => real.len() >= 8,
        _ => false,
    }
}

static BRAND_EXACT_DOMAINS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    PROTECTED_BRANDS
        .iter()
        .flat_map(|b| b.domains.iter().copied())
        .filter(|d| !d.ends_with(".*"))
        .collect()
});

static BRAND_WILDCARD_PREFIXES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    PROTECTED_BRANDS
        .iter()
        .flat_map(|b| b.domains.iter().copied())
        .filter_map(|d| d.strip_suffix(".*"))
        .collect()
});

/// True if `registrable` belongs to a protected brand.
pub fn is_brand_domain(registrable: &str) -> bool {
    if BRAND_EXACT_DOMAINS.contains(registrable) {
        return true;
    }
    let label = primary_domain_label(registrable);
    BRAND_WILDCARD_PREFIXES
        .iter()
        .any(|&prefix| label == prefix && is_country_site(registrable, prefix))
}

/// Check if a sender's display name or domain impersonates a protected brand without belonging
/// to any of that brand's official domains. Returns `(brand_label, actual_registrable_domain)`.
pub fn detect_brand_impersonation(sender: &ParsedSender) -> Option<(&'static str, String)> {
    if sender.registrable.is_empty() && sender.display_name.is_empty() {
        return None;
    }
    let (name, github_account) = split_github_note(&sender.display_name);
    let words = name_words(name);
    // Anyone can open a mailbox at a brand's own public mail service.
    let anyone = is_exact_freemail_domain(&sender.domain);
    // Apple forwards the mail for a hidden address from here, under the name of the sender.
    let forwarded = sender.domain == "privaterelay.appleid.com";
    let brand = PROTECTED_BRANDS
        .iter()
        .find(|brand| {
            !forwarded
                && (anyone || sender.registrable.is_empty() || !brand.owns(&sender.registrable))
                && !(github_account && brand.label == "GitHub")
                && brand.is_named_by(&words, &sender.registrable)
        })
        .map(|brand| brand.label)
        .or_else(|| {
            (!sender.registrable.is_empty())
                .then(|| {
                    DomainLook::new(&sender.registrable)
                        .imitated_brand()
                        .or_else(|| brand_before_domain(&sender.domain, &sender.registrable))
                })
                .flatten()
        })?;
    let shown_domain = if sender.registrable.is_empty() {
        sender.display_name.clone()
    } else {
        sender.registrable.clone()
    };
    Some((brand, shown_domain))
}

/// Split a display name into the name itself and whether that is an account on GitHub. A mailing list that
/// carries over what people write there signs it `alice (via GitHub)` or `github-actions[bot] (via GitHub)`.
/// GitHub itself never writes that. DocuSign and Google Docs do use `via` in their own mail, and so does
/// who imitates them.
fn split_github_note(name: &str) -> (&str, bool) {
    match name.trim_end().strip_suffix("(via GitHub)").map(str::trim) {
        None | Some("") => (name, false),
        Some(author) => (
            author,
            !author.contains(char::is_whitespace) && !author.eq_ignore_ascii_case("github"),
        ),
    }
}

/// The words of a display name in lowercase. A word also ends where the script changes, at a number, and
/// before a capital letter (`Apple安全中心`, `Microsoft365`, `AmazonPrime`).
fn name_words(name: &str) -> Vec<String> {
    let kind = |c: char| match c {
        _ if !c.is_alphanumeric() => 0,
        _ if c.is_numeric() => 1,
        _ if is_cjk_char(c) => 2,
        _ => 3,
    };
    let name: Vec<char> = normalize(name).chars().collect();
    name.chunk_by(|&a, &b| kind(a) == kind(b) && !(a.is_lowercase() && b.is_uppercase()))
        .filter(|word| word[0].is_alphanumeric())
        .map(|word| word.iter().collect::<String>().to_lowercase())
        .collect()
}

/// True if `token` is the first word or words of `words` run together (`Office 365`, `Wells Fargo`).
fn spells(words: &[String], token: &str) -> bool {
    let mut rest = token;
    for word in words {
        match rest.strip_prefix(word.as_str()) {
            Some("") => return true,
            Some(left) => rest = left,
            None => return false,
        }
    }
    false
}

/// True if `domain` embeds standalone phishing bait words (`secure-update-center.top`, `account-verify.org`).
pub fn is_bait_domain(reg_domain: &str) -> bool {
    let label = primary_domain_label(reg_domain).to_ascii_lowercase();
    if !label.contains('-') {
        return false;
    }
    let parts: Vec<&str> = label.split('-').filter(|p| !p.is_empty()).collect();
    let bait_hits = parts
        .iter()
        .filter(|p| BAIT_AFFIXES.binary_search(p).is_ok())
        .count();
    bait_hits >= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bait_affixes_table_is_strictly_sorted() {
        assert!(BAIT_AFFIXES.windows(2).all(|w| w[0] < w[1]));
        assert!(COMPANY_WORDS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn bait_bases_are_found_for_every_affix_on_either_side() {
        for affix in BAIT_AFFIXES {
            for name in [
                format!("{affix}-acme"),
                format!("{affix}acme"),
                format!("acme-{affix}"),
                format!("acme{affix}"),
                format!("acme-{affix}-verify"),
            ] {
                assert!(has_bait_affix(&name, "acme"), "{name}");
                let mut found = false;
                visit_bait_bases(&name, |base| found |= base == "acme");
                assert!(found, "{name}");
            }
        }
    }
}
