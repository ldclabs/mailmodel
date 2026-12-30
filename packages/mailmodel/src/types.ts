export type RiskLevel = "none" | "low" | "medium" | "high";

export type MailCategory =
  | "primary"
  | "purchases"
  | "social"
  | "updates"
  | "forums"
  | "promotions";

export interface CategoryAssessment {
  category: MailCategory;
  confidence_bps: number;
}

export type MessageSource =
  | "smtp_inbound"
  | "internal_authenticated"
  | "end_to_end_signed"
  | "legacy_archive";

export type FeedbackLabel = "spam" | "not_spam" | "allowed";

export type AssumedAuth = "none" | "pass" | "fail";

export type GuardReasonCode =
  | "link_text_mismatch"
  | "link_ip_address"
  | "link_punycode"
  | "link_userinfo_spoof"
  | "link_shortener_to_login"
  | "link_free_host_login"
  | "link_stored_page"
  | "link_resembles_target"
  | "lookalike_correspondent_domain"
  | "brand_impersonation"
  | "address_in_display_name"
  | "known_name_other_address"
  | "poses_as_mail_provider"
  | "payment_request"
  | "link_carries_reader_address"
  | "reply_to_unrelated_freemail"
  | "html_password_form"
  | "qr_code_auth_lure"
  | "envelope_from_mismatch"
  | "html_external_form"
  | "html_meta_refresh"
  | "html_hidden_deception"
  | "mixed_script_homograph"
  | "disguised_word"
  | "risky_executable_attachment"
  | "double_extension_attachment"
  | "html_attachment"
  | "alias_unexpected_domain"
  | "dmarc_failed"
  | "mx_blocklist_hit"
  | "newly_registered_domain"
  | "personal_learner_spam"
  | "spam_wording";

export interface GuardReason {
  code: GuardReasonCode;
  params?: string[];
}

export interface PhishingAssessment {
  level: RiskLevel;
  score: number;
  reasons?: GuardReason[];
}

export interface SpamAssessment {
  level: RiskLevel;
  probability_bps: number;
  flagged: boolean;
  protected_known_or_transactional?: boolean;
  reasons?: GuardReason[];
}

export interface GuardVerdict {
  v: number;
  engine_rev: number;
  body_evaluated: boolean;
  reset_epoch?: number;
  phishing: PhishingAssessment;
  spam: SpamAssessment;
  category: CategoryAssessment;
  user_verdict?: FeedbackLabel;
}

export interface AttachmentInput {
  filename?: string | null;
  contentType?: string | null;
  content_type?: string | null;
  type?: string | null;
  size?: number | null;
  isInlineCid?: boolean | null;
  is_inline_cid?: boolean | null;
  isCloudLink?: boolean | null;
  is_cloud_link?: boolean | null;
}

/** `dmarcPass: true` alone proves the author domain. A `false` in either result overrides it. */
export interface TransportAuthInput {
  source?: MessageSource | null;
  dmarcPass?: boolean | null;
  dmarc_pass?: boolean | null;
  authorPass?: boolean | null;
  author_pass?: boolean | null;
  cryptoSignatureVerified?: boolean | null;
  crypto_signature_verified?: boolean | null;
  outerFromMismatch?: boolean | null;
  outer_from_mismatch?: boolean | null;
  resealedForward?: boolean | null;
  resealed_forward?: boolean | null;
  dnsblHits?: number | null;
  dnsbl_hits?: number | null;
  mxDnsblHits?: number | null;
  mx_dnsbl_hits?: number | null;
  uriDnsblHits?: number | null;
  uri_dnsbl_hits?: number | null;
  mxUriDnsblHits?: number | null;
  mx_uri_dnsbl_hits?: number | null;
  domainAgeDays?: number | null;
  domain_age_days?: number | null;
  ptrMissing?: boolean | null;
  ptr_missing?: boolean | null;
  heloSuspect?: boolean | null;
  helo_suspect?: boolean | null;
}

export interface MessageInput {
  subject?: string | null;
  from?: string | null;
  fromAddr?: string | null;
  replyTo?: string[] | null;
  reply_to?: string[] | null;
  mailFrom?: string | null;
  mail_from?: string | null;
  rcptTo?: string | null;
  rcpt_to?: string | null;
  text?: string | null;
  html?: string | null;
  rawHtml?: string | null;
  bodyPresent?: boolean | null;
  body_present?: boolean | null;
  attachments?: AttachmentInput[] | null;
  hasListHeaders?: boolean | null;
  has_list_headers?: boolean | null;
  hasListId?: boolean | null;
  has_list_id?: boolean | null;
  hasListPost?: boolean | null;
  has_list_post?: boolean | null;
  hasListUnsubscribe?: boolean | null;
  has_list_unsubscribe?: boolean | null;
  isAutoSubmitted?: boolean | null;
  is_auto_submitted?: boolean | null;
  hasThreadHeaders?: boolean | null;
  has_thread_headers?: boolean | null;
  isAiOrigin?: boolean | null;
  is_ai_origin?: boolean | null;
  senderVerified?: boolean | null;
  sender_verified?: boolean | null;
  auth?: TransportAuthInput | null;
  trustedSenders?: string[] | null;
  trusted_senders?: string[] | null;
  knownCorrespondents?: string[] | null;
  known_correspondents?: string[] | null;
}

export interface EmlOptions {
  defaultAuth?: AssumedAuth | null;
  default_auth?: AssumedAuth | null;
  trustedSenders?: string[] | null;
  trusted_senders?: string[] | null;
  knownCorrespondents?: string[] | null;
  known_correspondents?: string[] | null;
  /**
   * Names (`authserv-id`) under which your receiving server writes `Authentication-Results`, such as
   * `"mx.example.com"`. Headers under any other name are then ignored as forged. Without it the topmost
   * header is believed, which is safe only behind a server that always writes its own.
   */
  trustedAuthservIds?: string[] | null;
  trusted_authserv_ids?: string[] | null;
}

export interface SanitizedHtml {
  html: string;
  visible_text: string;
  blocked_remote_images: number;
  total_images: number;
  forms: number;
  password_inputs: number;
  meta_refreshes: number;
  hidden_elements: number;
  hidden_text_bytes: number;
}

export type MailGuardState = Record<string, unknown>;
