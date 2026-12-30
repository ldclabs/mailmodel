//! Six-way Gmail-style inbox categorization (`Primary`, `Purchases`, `Social`, `Updates`,
//! `Forums`, `Promotions`), combining RFC 2369/2919/3834 protocol invariants and multilingual
//! structural grammars with the compact `MMC3` (`49,272`-byte, `16,384`-slot 6-class 4-bit)
//! discretely refined residual statistical table (`category_words.bin`).

use crate::html::HtmlFacts;
use crate::links::{ParsedSender, is_freemail_domain};
use crate::prior::{hash_slices, says_something};
use crate::rules::LinkSummary;
use crate::text::{TextFacts, lowercase_fast, tokenize_for_prior, truncate_utf8};
use crate::types::{
    CategoryAssessment, CorrespondentOracle, GuardMessage, MailCategory, MessageSource,
};

/// 4-byte format tag at the start of `category_words.bin`.
pub const CAT_TABLE_MAGIC: [u8; 4] = *b"MMC3";

/// Number of inbox categories (`Primary`, `Purchases`, `Social`, `Updates`, `Forums`, `Promotions`).
pub const CAT_COUNT: usize = 6;

/// Bits of a category feature slot (`2^14 = 16,384` 6-class slots).
pub const CAT_SLOT_BITS: u32 = 14;

/// Total feature slots in `category_words.bin` (`12,288` unigrams + `4,096` bigrams).
pub const CAT_SLOTS: usize = 1 << CAT_SLOT_BITS;

/// Partition 1: `[0..CAT_UNIGRAM_SLOTS)` holds subject, body, and sender local-part unigrams.
pub const CAT_UNIGRAM_SLOTS: usize = 3 * (CAT_SLOTS / 4);

/// Partition 2: `[CAT_UNIGRAM_SLOTS..CAT_SLOTS)` holds adjacent co-occurrence bigrams.
pub const CAT_BIGRAM_SLOTS: usize = CAT_SLOTS - CAT_UNIGRAM_SLOTS;

/// Shared 4-bit codebook length (`unit_codebook[0] == 0.0`).
pub const CAT_CODEBOOK_LEN: usize = 16;

/// Header byte size: 4B magic + 4B flags + `6 * 4B` biases + `6 * 4B` class scales + `16 * 4B` codebook (`120` B).
pub const CAT_TABLE_HEADER: usize = 8 + CAT_COUNT * 4 + CAT_COUNT * 4 + CAT_CODEBOOK_LEN * 4;

/// Total byte size of `category_words.bin` (`120 + 16,384 * 3 = 49,272` bytes, ~48.1 KiB).
pub const CAT_TABLE_BYTES: usize = CAT_TABLE_HEADER + CAT_SLOTS * 3;

/// Embedded `MMC3` 6-class 4-bit quantized residual word/bigram table.
static CAT_TABLE: &[u8; CAT_TABLE_BYTES] = include_bytes!("category_words.bin");

/// Strictly sorted social network and creator community registrable domains.
const SOCIAL_DOMAINS: &[&str] = &[
    "bilibili.com",
    "bsky.app",
    "discord.com",
    "douban.com",
    "facebook.com",
    "facebookmail.com",
    "instagram.com",
    "line.me",
    "linkedin.com",
    "pinterest.com",
    "quora.com",
    "snapchat.com",
    "telegram.org",
    "threads.net",
    "tiktok.com",
    "tumblr.com",
    "twitch.tv",
    "twitter.com",
    "vk.com",
    "weibo.com",
    "x.com",
    "xiaohongshu.com",
    "youtube.com",
    "zhihu.com",
];

/// Strictly sorted automated issue-tracker, code-hosting, CI/CD, and cloud operations domains
/// whose notifications belong in `Updates` even when carrying `List-Id` headers.
const DEVOPS_AND_ISSUE_DOMAINS: &[&str] = &[
    "atlassian.com",
    "atlassian.net",
    "bitbucket.org",
    "circleci.com",
    "cloudflare.com",
    "datadoghq.com",
    "digitalocean.com",
    "docker.com",
    "fly.io",
    "gitea.com",
    "gitea.io",
    "github.com",
    "gitlab.com",
    "heroku.com",
    "linear.app",
    "netlify.com",
    "npmjs.com",
    "pagerduty.com",
    "pypi.org",
    "railway.app",
    "render.com",
    "sentry.io",
    "supabase.com",
    "tailscale.com",
    "vercel.com",
];

/// Strictly sorted public discussion group and mailing-list hosting domains.
const FORUM_DOMAINS: &[&str] = &[
    "discourse.group",
    "discourse.org",
    "googlegroups.com",
    "groups.io",
    "ietf.org",
    "kernel.org",
    "lists.apache.org",
    "lists.debian.org",
    "lists.fedoraproject.org",
    "lists.ubuntu.com",
    "postgresql.org",
];

pub(crate) const CATEGORY_BODY_BYTES: usize = 6_144;

/// Extract sorted, deduplicated category feature slots (`[0..CAT_SLOTS)`) from subject, visible body,
/// and sender local-part role token.
pub fn category_word_slots(
    subject: &str,
    visible_body: &str,
    sender_local: &str,
    ignore: Option<&dyn Fn(&str) -> bool>,
) -> Vec<u16> {
    let body_prefix = truncate_utf8(visible_body, CATEGORY_BODY_BYTES);
    let (raw_subj, raw_body) = tokenize_for_prior(subject, body_prefix);
    slots_from_words(&raw_subj, &raw_body, sender_local, ignore)
}

pub(crate) fn slots_from_words(
    raw_subj: &[impl AsRef<str>],
    raw_body: &[impl AsRef<str>],
    sender_local: &str,
    ignore: Option<&dyn Fn(&str) -> bool>,
) -> Vec<u16> {
    let keep = |w: &str| says_something(w) && !ignore.is_some_and(|skip| skip(w));

    let mut slots = Vec::with_capacity(raw_subj.len() * 3 + raw_body.len().min(192) * 2 + 8);

    let local_role = base_local_role(sender_local);
    if (2..=20).contains(&local_role.len())
        && local_role.bytes().all(|b| b.is_ascii_alphabetic())
        && !ignore.is_some_and(|skip| skip(local_role))
    {
        slots.push(cat_unigram_slot(b"loc:", local_role));
    }

    let mut prev_s: Option<&str> = None;
    for w in raw_subj.iter().map(AsRef::as_ref).filter(|w| keep(w)) {
        slots.push(cat_unigram_slot(b"s:", w));
        if let Some(p) = prev_s {
            slots.push(cat_bigram_slot(b"sp:", p, w));
        }
        prev_s = Some(w);
    }

    let mut prev_b: Option<&str> = None;
    for (idx, w) in raw_body
        .iter()
        .map(AsRef::as_ref)
        .filter(|w| keep(w))
        .take(256)
        .enumerate()
    {
        slots.push(cat_unigram_slot(b"b:", w));
        if idx < 192
            && let Some(p) = prev_b
        {
            slots.push(cat_bigram_slot(b"bp:", p, w));
        }
        prev_b = Some(w);
    }

    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Visit every canonical `(prefix, first, second, slot16)` category feature extracted from a
/// message so `train-category` can filter multi-sender exact features without duplicating rules.
pub fn visit_category_features(
    subject: &str,
    visible_body: &str,
    sender_local: &str,
    ignore: Option<&dyn Fn(&str) -> bool>,
    mut emit: impl FnMut(&[u8], &str, Option<&str>, u16),
) {
    let body_prefix = truncate_utf8(visible_body, CATEGORY_BODY_BYTES);
    let (raw_subj, raw_body) = tokenize_for_prior(subject, body_prefix);
    let keep = |w: &str| says_something(w) && !ignore.is_some_and(|skip| skip(w));

    let local_role = base_local_role(sender_local);
    if (2..=20).contains(&local_role.len())
        && local_role.bytes().all(|b| b.is_ascii_alphabetic())
        && !ignore.is_some_and(|skip| skip(local_role))
    {
        emit(
            b"loc:",
            local_role,
            None,
            cat_unigram_slot(b"loc:", local_role),
        );
    }

    let mut prev_s: Option<&str> = None;
    for w in raw_subj.iter().map(String::as_str).filter(|w| keep(w)) {
        emit(b"s:", w, None, cat_unigram_slot(b"s:", w));
        if let Some(p) = prev_s {
            emit(b"sp:", p, Some(w), cat_bigram_slot(b"sp:", p, w));
        }
        prev_s = Some(w);
    }

    let mut prev_b: Option<&str> = None;
    for (idx, w) in raw_body
        .iter()
        .map(String::as_str)
        .filter(|w| keep(w))
        .take(256)
        .enumerate()
    {
        emit(b"b:", w, None, cat_unigram_slot(b"b:", w));
        if idx < 192
            && let Some(p) = prev_b
        {
            emit(b"bp:", p, Some(w), cat_bigram_slot(b"bp:", p, w));
        }
        prev_b = Some(w);
    }
}

/// Sublinear length damping `1 / sqrt(N + 6)` for 6-class category word/bigram sums.
#[inline]
pub fn cat_length_factor(slot_count: usize) -> f32 {
    1.0 / ((slot_count + 6) as f32).sqrt()
}

fn cat_unigram_slot(prefix: &[u8], word: &str) -> u16 {
    (hash_slices(&[prefix, word.as_bytes()]) % (CAT_UNIGRAM_SLOTS as u32)) as u16
}

fn cat_bigram_slot(prefix: &[u8], first: &str, second: &str) -> u16 {
    let h = hash_slices(&[prefix, first.as_bytes(), b"\x1f", second.as_bytes()]);
    (CAT_UNIGRAM_SLOTS as u16) + ((h % (CAT_BIGRAM_SLOTS as u32)) as u16)
}

#[inline]
fn read_f32(table: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([table[at], table[at + 1], table[at + 2], table[at + 3]])
}

/// Evaluate residual 6-class statistical logits from an explicit `MMC3` byte slice.
pub fn category_table_logits_from_bytes(table: &[u8], slots: &[u16]) -> [f32; CAT_COUNT] {
    if table.len() != CAT_TABLE_BYTES || table[..4] != CAT_TABLE_MAGIC {
        return [0.0; CAT_COUNT];
    }
    let flags = u32::from_le_bytes([table[4], table[5], table[6], table[7]]);
    if flags == 0 {
        return [0.0; CAT_COUNT];
    }

    let mut bias = [0.0f32; CAT_COUNT];
    let mut scale = [0.0f32; CAT_COUNT];
    for c in 0..CAT_COUNT {
        bias[c] = read_f32(table, 8 + 4 * c);
        scale[c] = read_f32(table, 8 + CAT_COUNT * 4 + 4 * c);
    }
    let cb_base = 8 + CAT_COUNT * 8;
    let mut cb = [0.0f32; CAT_CODEBOOK_LEN];
    for (i, dst) in cb.iter_mut().enumerate() {
        *dst = read_f32(table, cb_base + 4 * i);
    }

    let body = &table[CAT_TABLE_HEADER..];
    let factor = cat_length_factor(slots.len());
    let mut sums = [0.0f32; CAT_COUNT];

    for &s in slots {
        let off = ((s as usize) & (CAT_SLOTS - 1)) * 3;
        let b0 = body[off];
        let b1 = body[off + 1];
        let b2 = body[off + 2];
        sums[0] += cb[usize::from(b0 & 0x0F)];
        sums[1] += cb[usize::from(b0 >> 4)];
        sums[2] += cb[usize::from(b1 & 0x0F)];
        sums[3] += cb[usize::from(b1 >> 4)];
        sums[4] += cb[usize::from(b2 & 0x0F)];
        sums[5] += cb[usize::from(b2 >> 4)];
    }

    let mut out = [0.0f32; CAT_COUNT];
    for c in 0..CAT_COUNT {
        out[c] = bias[c] + sums[c] * scale[c] * factor;
    }
    out
}

/// Evaluate residual 6-class statistical logits from the embedded `category_words.bin`.
pub fn category_table_logits(slots: &[u16]) -> [f32; CAT_COUNT] {
    category_table_logits_from_bytes(CAT_TABLE, slots)
}

/// Compute Layer-1 deterministic RFC protocol, sender-role, domain-taxonomy, URL-structure, and
/// multilingual grammar logits `[Primary, Purchases, Social, Updates, Forums, Promotions]`.
pub fn protocol_and_grammar_logits(
    msg: &GuardMessage<'_>,
    sender: &ParsedSender,
    html: Option<&HtmlFacts>,
    links: &LinkSummary,
    text: &TextFacts,
    visible_body: &str,
    is_known_correspondent: bool,
) -> [f32; CAT_COUNT] {
    const PRIMARY: usize = 0;
    const PURCHASES: usize = 1;
    const SOCIAL: usize = 2;
    const UPDATES: usize = 3;
    const FORUMS: usize = 4;
    const PROMOTIONS: usize = 5;

    let mut z = [0.0f32; CAT_COUNT];

    let eff_list_id = msg.has_list_id;
    let eff_list_post = msg.has_list_post;
    let eff_unsub =
        msg.has_list_unsubscribe || (msg.has_list_headers && !eff_list_id && !eff_list_post);
    let any_list = msg.has_list_headers || eff_list_id || eff_list_post || eff_unsub;

    let local_role = base_local_role(&sender.local);
    let is_noreply_or_bot = msg.is_auto_submitted
        || msg.is_ai_origin
        || is_automated_bot_local(&sender.local, local_role);
    let is_sec_or_bill_local = is_updates_role_local(local_role);
    let is_order_local = is_purchases_role_local(local_role);
    let is_promo_local = is_promotions_role_local(local_role);
    let freemail = !sender.registrable.is_empty() && is_freemail_domain(&sender.registrable);

    let is_social_domain = !sender.registrable.is_empty()
        && SOCIAL_DOMAINS
            .binary_search(&sender.registrable.as_str())
            .is_ok();
    let is_devops_domain = !sender.registrable.is_empty()
        && DEVOPS_AND_ISSUE_DOMAINS
            .binary_search(&sender.registrable.as_str())
            .is_ok();
    let is_forum_domain = (!sender.registrable.is_empty()
        && FORUM_DOMAINS
            .binary_search(&sender.registrable.as_str())
            .is_ok())
        || sender.domain.starts_with("lists.")
        || sender.domain.starts_with("forum.")
        || sender.domain.starts_with("forums.")
        || sender.domain.starts_with("community.")
        || sender.domain.starts_with("discuss.")
        || sender.domain.starts_with("bbs.");

    let (has_forum_url, has_social_url) =
        inspect_category_url_shapes(html, text, &sender.registrable);

    let subj_lower = lowercase_fast(msg.subject);
    let body_sample = lowercase_fast(truncate_utf8(visible_body, 4_096));

    let subject_hits = GRAMMAR.scan(&subj_lower, false);
    let body_hits = GRAMMAR.scan(&body_sample, false);
    let has = |idx: usize| subject_hits[idx] != 0 || body_hits[idx] != 0;

    let sec_otp_subj = subject_hits[0] != 0;
    let sec_otp = sec_otp_subj || (!eff_unsub && body_hits[0] != 0);
    let order_ship_subj = subject_hits[1] != 0;
    let order_ship = order_ship_subj || (!sec_otp_subj && !eff_unsub && body_hits[1] != 0);
    let social_act = subject_hits[2] != 0 || (body_hits[2] != 0 && !is_devops_domain);
    let promo_subject = subject_hits[3] != 0;
    let promo_body = body_hits[3] != 0;
    let newsletter_subj = subject_hits[4] != 0;
    let newsletter_ed = has(4);
    let update_subj = subject_hits[5] != 0;
    let update_alert = update_subj || (body_hits[5] != 0 && !promo_subject && !order_ship_subj);
    let automated_noreply_footer = has(6);
    let marketing_footer = has(7);
    let corporate_footer = has(8);
    let unsub_footer = has(9);

    let bracket_tag = has_subject_list_tag(msg.subject);
    let discussion = has_forum_url
        || is_forum_domain
        || (eff_list_id && (bracket_tag || msg.has_thread_headers || !eff_unsub));
    let receipt = order_ship_subj && !sec_otp_subj && !promo_subject;
    let service = sec_otp || update_alert || is_sec_or_bill_local || is_devops_domain;
    let promo_deal =
        promo_subject || (promo_body && !order_ship_subj && !sec_otp_subj && !update_subj);
    let clearly_service_notice =
        service || is_sec_or_bill_local || is_devops_domain || automated_noreply_footer;
    let digest = newsletter_subj
        || (newsletter_ed
            && (is_promo_local
                || marketing_footer
                || (!clearly_service_notice && (eff_unsub || unsub_footer))));
    let social_notice = !sec_otp
        && !receipt
        && (has_social_url || social_act || (is_social_domain && (any_list || is_noreply_or_bot)));
    let heavy_marketing_layout = !is_known_correspondent
        && !freemail
        && !is_noreply_or_bot
        && !clearly_service_notice
        && !msg.has_thread_headers
        && html.is_some_and(|h| h.images >= 6 && links.total_links >= 10);
    let automated_layout = !is_known_correspondent
        && !freemail
        && !msg.has_thread_headers
        && (automated_noreply_footer
            || corporate_footer
            || unsub_footer
            || html.is_some_and(|h| h.images >= 4 && links.total_links >= 8));
    let has_calendar_att = msg.attachments.iter().any(|a| {
        !a.is_inline_cid
            && (a.content_type.eq_ignore_ascii_case("text/calendar")
                || a.filename.ends_with(".ics"))
    });
    let human_reply = msg.has_thread_headers
        && !any_list
        && !is_noreply_or_bot
        && !is_devops_domain
        && !is_sec_or_bill_local
        && !sec_otp_subj
        && !receipt
        && !is_order_local
        && !is_social_domain
        && !discussion;

    // 1. Forums (`论坛`): RFC 2369 `List-Post` discussion lists & forums (excluding DevOps bots
    //    and one-way `noreply@` notifications that happen to carry `List-Id`).
    if is_devops_domain && (is_noreply_or_bot || eff_list_id || automated_noreply_footer) {
        z[UPDATES] += 4.4;
        z[FORUMS] -= 4.5;
    } else if eff_list_post && discussion && !is_noreply_or_bot {
        z[FORUMS] += 5.4;
        z[PROMOTIONS] -= 1.8;
        z[UPDATES] -= 1.2;
    } else if eff_list_id && is_noreply_or_bot {
        // One-way automated `noreply@` notifications carrying `List-Id` without `List-Post`
        // (e.g. Discourse / platform digests) belong in `Updates`.
        z[UPDATES] += 2.8;
        z[FORUMS] -= 3.2;
        z[PRIMARY] -= 2.4;
    } else if (is_forum_domain || (has_forum_url && (any_list || bracket_tag))) && !sec_otp {
        z[FORUMS] += 4.6;
        z[PROMOTIONS] -= 1.4;
    } else if eff_list_id {
        z[FORUMS] -= 3.8;
        z[PRIMARY] -= 2.4;
        if service {
            z[UPDATES] += 2.4;
        } else {
            z[UPDATES] += 1.6;
            z[PROMOTIONS] += 0.8;
        }
    } else {
        // Without mailing-list discussion headers, a forum host, or a forum thread URL, never Forums.
        z[FORUMS] -= 6.5;
    }

    // 2. Social (`社交`): Social-network domains, ActivityPub URLs, and social-graph notifications.
    if is_social_domain && !sec_otp && !order_ship_subj {
        if any_list
            || is_noreply_or_bot
            || automated_noreply_footer
            || corporate_footer
            || marketing_footer
            || unsub_footer
            || social_act
        {
            z[SOCIAL] += 6.4;
            z[PROMOTIONS] -= 2.0;
        } else {
            z[PRIMARY] += 1.4;
        }
    }
    if has_social_url && !sec_otp && !order_ship {
        z[SOCIAL] += 4.4;
        z[PROMOTIONS] -= 1.4;
    }
    if social_act && !sec_otp && !order_ship {
        z[SOCIAL] += if any_list
            || is_noreply_or_bot
            || marketing_footer
            || corporate_footer
            || unsub_footer
        {
            3.8
        } else {
            2.2
        };
        z[PROMOTIONS] -= 1.2;
    }
    if !is_social_domain && !social_notice {
        z[SOCIAL] -= 2.0;
    }

    // 3. Purchases (`购物`): E-commerce orders, shipping/parcel tracking, and store purchase receipts.
    if receipt {
        z[PURCHASES] += 6.8;
        z[PROMOTIONS] -= 2.0;
        z[UPDATES] -= 0.8;
    } else if order_ship && !sec_otp && !promo_subject {
        z[PURCHASES] += if !promo_deal && !eff_unsub {
            5.0
        } else if !promo_deal {
            3.2
        } else {
            1.2
        };
    }
    if is_order_local && !promo_subject && !sec_otp && (!service || order_ship) {
        z[PURCHASES] += if !eff_unsub { 3.2 } else { 1.6 };
    }
    if !order_ship && !is_order_local {
        z[PURCHASES] -= 2.2;
    } else if is_sec_or_bill_local && !receipt && !is_order_local {
        z[PURCHASES] -= 1.6;
    }

    // 4. Bulk / `List-Unsubscribe` baseline: separates commercial/editorial blasts (`Promotions`)
    //    from authenticated transactional/service notices (`Updates`).
    let has_promo_clue = promo_deal
        || digest
        || is_promo_local
        || (marketing_footer && !is_noreply_or_bot)
        || heavy_marketing_layout;
    if eff_unsub && !discussion && !msg.has_thread_headers && !receipt {
        z[PRIMARY] -= 3.0;
        if service || is_devops_domain || (!has_promo_clue && is_noreply_or_bot) {
            z[UPDATES] += 2.4;
            z[PROMOTIONS] += 0.2;
        } else if !social_notice {
            if has_promo_clue {
                z[PROMOTIONS] += 2.0;
                z[UPDATES] += 0.8;
            } else {
                z[UPDATES] += 1.8;
                z[PROMOTIONS] += 1.2;
            }
            if !order_ship {
                z[PURCHASES] -= 1.8;
            }
        }
    }

    // 5. Promotions (`推广`): Deals, coupons, product launches, editorial newsletters, marketing blasts.
    if promo_subject && !sec_otp_subj && !receipt {
        z[PROMOTIONS] += 4.2;
        z[UPDATES] -= 1.2;
        z[PRIMARY] -= 2.0;
    } else if promo_deal && !service {
        z[PROMOTIONS] += if any_list || marketing_footer || unsub_footer || heavy_marketing_layout {
            3.0
        } else {
            1.4
        };
        z[UPDATES] -= 0.8;
        z[PRIMARY] -= 1.6;
    }
    if digest && !service && !receipt {
        z[PROMOTIONS] += 2.8;
        z[UPDATES] -= 0.8;
        z[PRIMARY] -= 1.8;
    }
    if is_promo_local
        && !service
        && !order_ship
        && (digest || promo_deal || any_list || marketing_footer || unsub_footer)
    {
        z[PROMOTIONS] += 2.8;
        z[UPDATES] -= 0.6;
        z[PRIMARY] -= 1.8;
    }
    if marketing_footer
        && !service
        && !is_noreply_or_bot
        && !discussion
        && !receipt
        && !social_notice
        && !is_known_correspondent
    {
        z[PROMOTIONS] += 1.6;
        z[PRIMARY] -= 1.2;
    }
    if heavy_marketing_layout
        && (eff_unsub || marketing_footer || unsub_footer)
        && !service
        && !receipt
        && !discussion
    {
        z[PROMOTIONS] += 1.8;
        z[UPDATES] -= 0.6;
    }

    // 6. Updates (`动态`): OTP/security alerts, billing/statements, DevOps/CI, calendar & automated notices.
    if sec_otp {
        z[UPDATES] += 5.2;
        z[PROMOTIONS] -= 2.2;
        z[SOCIAL] -= 1.8;
        z[PRIMARY] -= 2.6;
    }
    if update_alert && !receipt {
        z[UPDATES] += if update_subj { 3.8 } else { 2.6 };
        z[PROMOTIONS] -= if update_subj { 1.4 } else { 0.8 };
        z[PRIMARY] -= 1.8;
    }
    if is_sec_or_bill_local && !receipt {
        z[UPDATES] += 2.6;
        z[PROMOTIONS] -= 1.0;
        z[PRIMARY] -= 2.0;
    }
    if is_noreply_or_bot && !receipt && !social_notice && !promo_subject && !digest {
        z[UPDATES] += 2.4;
        z[PRIMARY] -= 2.8;
    } else if automated_layout && !receipt && !social_notice && !promo_subject && !digest {
        z[UPDATES] += 2.0;
        z[PRIMARY] -= 2.2;
    }
    if !any_list
        && !freemail
        && !msg.has_thread_headers
        && !is_known_correspondent
        && links.total_links > 3
        && !receipt
        && !order_ship
        && !promo_subject
    {
        z[UPDATES] += 1.6;
    }
    if has_calendar_att && !promo_subject && !receipt {
        z[UPDATES] += 2.0;
    }

    // 7. Primary (`主要`): Direct 1:1 human & business correspondence.
    if human_reply {
        z[PRIMARY] += 4.6;
        z[UPDATES] -= 1.0;
    }
    if is_known_correspondent
        && !any_list
        && !is_noreply_or_bot
        && !is_promo_local
        && !sec_otp_subj
        && !receipt
        && !discussion
    {
        z[PRIMARY] += 4.2;
        z[UPDATES] -= 1.0;
    }
    if !any_list
        && !is_noreply_or_bot
        && !automated_layout
        && !marketing_footer
        && !service
        && !order_ship
        && !is_order_local
        && !is_promo_local
        && !promo_subject
        && !digest
        && !social_notice
        && !discussion
    {
        z[PRIMARY] += 3.4;
        if freemail {
            z[PRIMARY] += 1.8;
        }
        if html.is_none() || (links.total_links <= 2 && html.is_none_or(|h| h.images <= 1)) {
            z[PRIMARY] += 1.2;
        }
    }
    if matches!(
        msg.auth.source,
        MessageSource::InternalAuthenticated | MessageSource::EndToEndSigned
    ) && !msg.is_ai_origin
        && !any_list
    {
        z[PRIMARY] += 3.2;
    }

    z
}

/// Category-only path. Reuse exactly the same URL, text and classification
/// features as full evaluation, skipping both risk tracks and the sketch.
pub fn classify(msg: &GuardMessage<'_>, oracle: &dyn CorrespondentOracle) -> CategoryAssessment {
    if msg.auth.source == MessageSource::LegacyArchive {
        return CategoryAssessment::default();
    }
    let sender = crate::links::parse_sender(msg.from);
    let html = msg.raw_html.map(crate::html::extract_facts);
    let visible = crate::policy::visible_body(html.as_ref(), msg.text);
    let mut text = TextFacts {
        text_urls: crate::text::extract_urls(msg.subject),
        ..Default::default()
    };
    text.text_urls.extend(crate::text::extract_urls(&visible));
    // The highest link-count threshold in protocol_and_grammar_logits is ten.
    let total_links = crate::rules::distinct_links(html.as_ref(), &text)
        .take(10)
        .count();
    let links = LinkSummary {
        total_links,
        ..Default::default()
    };
    evaluate_category(msg, &sender, html.as_ref(), &links, &text, &visible, oracle)
}

/// Evaluate the 6-way Gmail-style inbox category and calibrated confidence (`0..=10_000` bps).
pub fn evaluate_category(
    msg: &GuardMessage<'_>,
    sender: &ParsedSender,
    html: Option<&HtmlFacts>,
    links: &LinkSummary,
    text: &TextFacts,
    visible_body: &str,
    oracle: &dyn CorrespondentOracle,
) -> CategoryAssessment {
    let slots = category_word_slots(msg.subject, visible_body, &sender.local, None);
    let base = base_scores(msg, sender, html, links, text, visible_body, oracle);
    combine(msg, base, &slots)
}

pub(crate) fn base_scores(
    msg: &GuardMessage<'_>,
    sender: &ParsedSender,
    html: Option<&HtmlFacts>,
    links: &LinkSummary,
    text: &TextFacts,
    visible_body: &str,
    oracle: &dyn CorrespondentOracle,
) -> [f32; CAT_COUNT] {
    let is_known_correspondent = !sender.address.is_empty()
        && msg.auth.proves_author()
        && (oracle.is_trusted_contact(&sender.address)
            || oracle.is_previous_correspondent(&sender.address));

    protocol_and_grammar_logits(
        msg,
        sender,
        html,
        links,
        text,
        visible_body,
        is_known_correspondent,
    )
}

pub(crate) fn combine(
    msg: &GuardMessage<'_>,
    mut logits: [f32; CAT_COUNT],
    slots: &[u16],
) -> CategoryAssessment {
    if msg.body_present || !msg.subject.is_empty() {
        let residual = category_table_logits(slots);
        for (dst, &r) in logits.iter_mut().zip(&residual) {
            *dst += r;
        }
    }

    let flags = u32::from_le_bytes(CAT_TABLE[4..8].try_into().unwrap());
    calibrated_assessment(&logits, flags)
}

/// Five bits per predicted class in the MMC3 flags word. Code zero
/// leaves confidence unchanged, including for small training sets.
pub fn temperature(code: u32) -> f32 {
    1.0 + (code & 31) as f32 / 8.0
}

/// Convert 6 class logits into `(best_category, softmax_confidence_bps)`.
pub fn logits_to_assessment(logits: &[f32; CAT_COUNT]) -> CategoryAssessment {
    calibrated_assessment(logits, 0)
}

fn calibrated_assessment(logits: &[f32; CAT_COUNT], flags: u32) -> CategoryAssessment {
    let mut best_idx = 0usize;
    let mut max_z = logits[0];
    for (i, &z) in logits.iter().enumerate().skip(1) {
        if z > max_z {
            max_z = z;
            best_idx = i;
        }
    }
    let t = temperature(flags >> (1 + 5 * best_idx));
    let mut sum_exp = 0.0f32;
    for &z in logits {
        sum_exp += ((z - max_z) / t).exp();
    }
    let prob = if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 };
    let confidence_bps = (prob * 10_000.0).round().clamp(0.0, 10_000.0) as u16;
    CategoryAssessment {
        category: MailCategory::from_index(best_idx),
        confidence_bps,
    }
}

fn base_local_role(local: &str) -> &str {
    local.split(['+', '.', '-', '_']).next().unwrap_or(local)
}

fn is_automated_bot_local(full_local: &str, base: &str) -> bool {
    full_local.contains("noreply")
        || full_local.contains("no-reply")
        || full_local.contains("no_reply")
        || full_local.contains("donotreply")
        || full_local.contains("do-not-reply")
        || full_local.contains("mailer-daemon")
        || matches!(
            base,
            "noreply"
                | "donotreply"
                | "notification"
                | "notifications"
                | "notify"
                | "alert"
                | "alerts"
                | "system"
                | "daemon"
                | "postmaster"
                | "automailer"
                | "automated"
                | "bounce"
                | "bounces"
                | "bot"
        )
}

fn is_updates_role_local(base: &str) -> bool {
    matches!(
        base,
        "security"
            | "verify"
            | "verification"
            | "auth"
            | "otp"
            | "billing"
            | "bill"
            | "invoice"
            | "invoices"
            | "statement"
            | "statements"
            | "account"
            | "accounts"
            | "status"
            | "monitor"
            | "monitoring"
            | "devops"
            | "ci"
            | "builds"
            | "deploy"
            | "notice"
            | "notices"
            | "cloud"
            | "pay"
            | "payment"
            | "payments"
            | "card"
            | "creditcard"
            | "bank"
            | "finance"
            | "tax"
            | "ticket"
            | "tickets"
            | "booking"
            | "bookings"
            | "reservation"
            | "reservations"
            | "calendar"
            | "invites"
            | "travel"
            | "reminder"
            | "reminders"
    )
}

fn is_purchases_role_local(base: &str) -> bool {
    matches!(
        base,
        "order"
            | "orders"
            | "shipping"
            | "shipment"
            | "delivery"
            | "fulfillment"
            | "tracking"
            | "receipt"
            | "receipts"
            | "shop"
            | "store"
    )
}

fn is_promotions_role_local(base: &str) -> bool {
    matches!(
        base,
        "marketing"
            | "promo"
            | "promotions"
            | "deal"
            | "deals"
            | "offer"
            | "offers"
            | "newsletter"
            | "newsletters"
            | "news"
            | "digest"
            | "weekly"
            | "monthly"
            | "event"
            | "events"
            | "webinar"
            | "campaign"
            | "campaigns"
            | "growth"
            | "discover"
            | "editor"
            | "editors"
            | "press"
    )
}

fn is_discourse_topic_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("/t/") else {
        return false;
    };
    let clean = rest.split(['?', '#']).next().unwrap_or(rest);
    let mut segs = clean.split('/').filter(|s| !s.is_empty());
    let Some(slug) = segs.next() else {
        return false;
    };
    let Some(topic_id) = segs.next() else {
        return false;
    };
    slug.len() >= 4
        && slug.contains('-')
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !topic_id.is_empty()
        && topic_id.len() <= 10
        && topic_id.bytes().all(|b| b.is_ascii_digit())
}

fn inspect_category_url_shapes(
    html: Option<&HtmlFacts>,
    text: &TextFacts,
    sender_reg: &str,
) -> (bool, bool) {
    let mut forum_url = false;
    let mut social_url = false;
    let allow_at_handle =
        !sender_reg.is_empty() && !matches!(sender_reg, "medium.com" | "substack.com");
    let urls = html
        .iter()
        .flat_map(|h| h.anchors.iter().map(|a| a.href.as_str()))
        .chain(text.text_urls.iter().map(AsRef::as_ref))
        .take(32);

    for u in urls {
        let lower: std::borrow::Cow<'_, str> = if u.bytes().any(|b| b.is_ascii_uppercase()) {
            std::borrow::Cow::Owned(u.to_ascii_lowercase())
        } else {
            std::borrow::Cow::Borrowed(u)
        };
        let Some(after_scheme) = lower
            .strip_prefix("https://")
            .or_else(|| lower.strip_prefix("http://"))
        else {
            continue;
        };
        let Some(slash) = after_scheme.find('/') else {
            continue;
        };
        let host = after_scheme[..slash]
            .split([':', '?', '#'])
            .next()
            .unwrap_or("");
        let same_sender_host = !sender_reg.is_empty()
            && (host == sender_reg
                || (host.len() > sender_reg.len()
                    && host.ends_with(sender_reg)
                    && host.as_bytes()[host.len() - sender_reg.len() - 1] == b'.'));
        let path = &after_scheme[slash..];
        if is_discourse_topic_path(path)
            || path.contains("/archives/list/")
            || path.contains("/pipermail/")
        {
            forum_url = true;
        }
        if (allow_at_handle
            && same_sender_host
            && path.starts_with("/@")
            && path[2..]
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric()))
            || (path.starts_with("/users/")
                && (path.contains("/statuses/") || path.contains("/follow")))
            || path.contains("/friend-requests")
            || path.contains("/friend_requests")
        {
            social_url = true;
        }
    }
    (forum_url, social_url)
}

fn has_subject_list_tag(subject: &str) -> bool {
    let trimmed = subject.trim_start();
    let rest = ["re:", "fw:", "fwd:"]
        .iter()
        .find_map(|p| {
            (trimmed.len() > p.len() && trimmed.get(..p.len())?.eq_ignore_ascii_case(p))
                .then(|| trimmed[p.len()..].trim_start())
        })
        .unwrap_or(trimmed);
    if let Some(after_open) = rest.strip_prefix('[')
        && let Some(close) = after_open.find(']')
    {
        return (2..=36).contains(&close);
    }
    false
}

static GRAMMAR: std::sync::LazyLock<crate::text::PhraseIndex<10>> =
    std::sync::LazyLock::new(|| {
        crate::text::PhraseIndex::new([
            // security_otp_grammar
            &[
                "verification code",
                "security code",
                "confirmation code",
                "one-time password",
                "one-time code",
                "verify your email",
                "confirm your email",
                "reset your password",
                "password reset",
                "new sign-in",
                "new login",
                "login alert",
                "security alert",
                "two-factor",
                "magic link",
                "验证码",
                "动态码",
                "校验码",
                "重置密码",
                "找回密码",
                "验证您的邮箱",
                "确认您的邮箱",
                "登录提醒",
                "安全提醒",
                "异地登录",
                "双重验证",
                "認証コード",
                "確認コード",
                "パスワードの再設定",
                "bestätigungscode",
                "passwort zurücksetzen",
                "code de vérification",
                "código de verificación",
            ],
            // order_shipping_grammar (e-commerce orders, parcels, store receipts; excludes generic bank transfers)
            &[
                "purchase receipt",
                "shipment confirmation",
                "order has been",
                "order received",
                "order placed",
                "refund for your order",
                "purchase successful",
                "purchase of ",
                "parcel is on",
                "shipping confirmation",
                "购物凭证",
                "订单支付",
                "物流更新",
                "货物已",
                "ご注文",
                "注文番号",
                "commande n°",
                "pedido enviado",
                "your order is",
                "delivery update",
                "package has been",
                "purchase details",
                "order #",
                "parcel delivered",
                "invoice for your order",
                "your purchase",
                "消费凭证",
                "您的购买",
                "行程订单",
                "order confirmation",
                "your order #",
                "order number",
                "thank you for your order",
                "thanks for your order",
                "has shipped",
                "been shipped",
                "out for delivery",
                "tracking number",
                "track your package",
                "delivery confirmation",
                "your receipt from ",
                "receipt from ",
                "thank you for your purchase",
                "thanks for your purchase",
                "purchase confirmation",
                "order receipt",
                "receipt for your purchase",
                "your order from",
                "thanks for shopping",
                "thank you for shopping",
                "arriving today",
                "已下单",
                "下单成功",
                "发货通知",
                "商品已发货",
                "order summary",
                "order details",
                "item shipped",
                "package delivered",
                "google play order",
                "订单确认",
                "您的订单",
                "订单已",
                "订单详情",
                "已发货",
                "正在派送",
                "运单号",
                "快递单号",
                "物流跟踪",
                "包裹已",
                "购买收据",
                "感谢您的购买",
                "购买成功",
                "ご注文の確認",
                "発送のお知らせ",
                "商品を発送",
                "追跡番号",
                "bestellbestätigung",
                "versandbestätigung",
                "sendungsverfolgung",
                "confirmation de commande",
                "votre commande",
                "confirmación de pedido",
            ],
            // social_activity_grammar
            &[
                "followed you",
                "started following",
                "new follower",
                "mentioned you",
                "replied to your",
                "commented on your",
                "liked your",
                "favourited your",
                "favorited your",
                "boosted your",
                "reblogged your",
                "retweeted your",
                "connection request",
                "friend request",
                "invited you to connect",
                "tagged you in",
                "关注了你",
                "新粉丝",
                "赞了你的",
                "喜欢了你的",
                "评论了你的",
                "回复了你的评论",
                "转发了你的",
                "提到了你",
                "好友请求",
                "邀请你建立联系",
                "フォローしました",
                "新しいフォロワー",
                "お気に入りに登録",
                "ブーストしました",
                "folgt dir",
                "hat deinen beitrag",
                "vous suit",
                "a aimé votre",
                "te sigue",
                "seguindo você",
                "подписался на вас",
            ],
            // promo_discount_grammar
            &[
                "% off",
                "save $",
                "discount code",
                "promo code",
                "coupon code",
                "save up to",
                "get up to",
                "sale ends",
                "off your first",
                "off your next",
                "discount on",
                "优惠活动",
                "专属优惠",
                "限时折扣",
                "折起",
                "flash sale",
                "limited time offer",
                "limited-time offer",
                "black friday",
                "cyber monday",
                "shop now",
                "claim offer",
                "exclusive deal",
                "early bird",
                "free trial",
                "upgrade to pro",
                "upgrade to plus",
                "limited time",
                "special offer",
                "product launch",
                "announcing ",
                "优惠券",
                "代金券",
                "限时优惠",
                "限时特惠",
                "立减",
                "满减",
                "领券",
                "大促",
                "抢购",
                "免费试用",
                "新品上市",
                "会员专享",
                "升级专业版",
                "重磅发布",
                "クーポン",
                "期間限定セール",
                "割引",
                "rabatt",
                "gutschein",
                "sonderangebot",
            ],
            // editorial_newsletter_grammar
            &[
                "weekly digest",
                "monthly digest",
                "weekly roundup",
                "monthly roundup",
                "newsletter",
                "stories for ",
                "top stories",
                "recommended for you",
                "min read",
                "minute read",
                "webinar",
                "register today",
                "join us live",
                "introducing ",
                "what's new in ",
                "this week in ",
                "read online",
                "edition #",
                "issue #",
                "周报",
                "周刊",
                "月刊",
                "精选推荐",
                "为你推荐",
                "热门文章",
                "阅读全文",
                "线上研讨会",
                "直播报名",
                "立即报名",
            ],
            // service_or_billing_update_grammar
            &[
                "password changed",
                "password has been",
                "security notification",
                "security notice",
                "new device",
                "service notice",
                "account activity",
                "subscription confirmation",
                "action required",
                "login successful",
                "billing statement",
                "your invoice",
                "invoice #",
                "support ticket",
                "ticket #",
                "scheduled maintenance",
                "status update",
                "已登录",
                "安全通知",
                "账号变更",
                "服务通知",
                "业务提醒",
                "审核通过",
                "审核结果",
                "实名认证",
                "subscription updated",
                "your account has",
                "statement for",
                "自动扣款",
                "服务变更",
                "monthly statement",
                "account statement",
                "statement is ready",
                "electronic invoice",
                "payment received",
                "payment failed",
                "payment due",
                "payment confirmation",
                "subscription renewal",
                "auto-renewal",
                "domain expiration",
                "certificate expiration",
                "usage alert",
                "quota",
                "withdrawal",
                "deposit confirmed",
                "payout",
                "transaction alert",
                "balance alert",
                "build failed",
                "workflow run",
                "pull request",
                "merged #",
                "closed #",
                "boarding pass",
                "flight confirmation",
                "itinerary",
                "privacy policy update",
                "terms of service",
                "电子发票",
                "月度账单",
                "信用卡账单",
                "电子账单",
                "还款提醒",
                "续费提醒",
                "到期提醒",
                "扣款成功",
                "交易提醒",
                "消费提醒",
                "动账提醒",
                "提现",
                "充值",
                "余额变动",
                "告警通知",
                "监控告警",
                "工单",
                "域名到期",
                "证书到期",
                "备案",
                "构建失败",
                "行程单",
                "航班提醒",
                "火车票",
                "出票成功",
                "酒店预订",
            ],
            // automated_noreply_footer (strong transactional/system automation signals -> Updates)
            &[
                "do not reply",
                "don't reply to this",
                "please do not reply",
                "automated message",
                "automated email",
                "automatically generated",
                "notification settings",
                "请勿直接回复",
                "请勿回复此邮件",
                "系统自动发送",
                "此邮件由系统自动",
            ],
            // marketing_footer (newsletter / mailing-campaign chrome -> Promotions unless service/forum)
            &[
                "view in browser",
                "view this email in your browser",
                "click here to unsubscribe",
                "unsubscribe from this list",
            ],
            // corporate_footer (non-personal organizational templates for strangers -> not Primary)
            &[
                "all rights reserved",
                "版权所有",
                "尊敬的客户",
                "尊敬的用户",
                "亲爱的用户",
            ],
            // unsub_footer (explicit subscription/preference footers -> non-Primary automated/bulk)
            &[
                "unsubscribe from",
                "email preferences",
                "manage preferences",
                "退订",
                "取消订阅",
            ],
        ])
    });

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_scales_confidence_without_changing_the_winner() {
        let scores = [1.0, 0.5, 2.0, 9.0, 0.0, 1.5];
        let initial = logits_to_assessment(&scores);
        let adjusted = calibrated_assessment(&scores, 1 | (16 << (1 + 3 * 5)));
        assert_eq!(initial.category, adjusted.category);
        assert!(adjusted.confidence_bps < initial.confidence_bps);
        assert_eq!(calibrated_assessment(&scores, 1 | (16 << 1)), initial);
    }

    #[test]
    fn category_domain_tables_are_strictly_sorted() {
        for table in [SOCIAL_DOMAINS, DEVOPS_AND_ISSUE_DOMAINS, FORUM_DOMAINS] {
            for pair in table.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "category domain table out of order: {:?} >= {:?}",
                    pair[0],
                    pair[1]
                );
            }
        }
    }
}
