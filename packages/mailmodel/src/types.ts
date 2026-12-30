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
  filename?: string;
  contentType?: string;
  content_type?: string;
  type?: string;
  size?: number;
  isInlineCid?: boolean;
  is_inline_cid?: boolean;
  isCloudLink?: boolean;
  is_cloud_link?: boolean;
}

export interface TransportAuthInput {
  source?: MessageSource;
  dmarc_pass?: boolean | null;
  author_pass?: boolean | null;
  crypto_signature_verified?: boolean;
  outer_from_mismatch?: boolean;
  resealed_forward?: boolean;
  dnsbl_hits?: number;
  mx_dnsbl_hits?: number;
  uri_dnsbl_hits?: number;
  mx_uri_dnsbl_hits?: number;
  domain_age_days?: number | null;
  ptr_missing?: boolean;
  helo_suspect?: boolean;
}

export interface MessageInput {
  subject?: string;
  from?: string;
  fromAddr?: string;
  replyTo?: string[];
  reply_to?: string[];
  mailFrom?: string | null;
  mail_from?: string | null;
  rcptTo?: string | null;
  rcpt_to?: string | null;
  text?: string;
  html?: string | null;
  rawHtml?: string | null;
  bodyPresent?: boolean;
  body_present?: boolean;
  attachments?: AttachmentInput[];
  hasListHeaders?: boolean;
  has_list_headers?: boolean;
  hasListId?: boolean;
  has_list_id?: boolean;
  hasListPost?: boolean;
  has_list_post?: boolean;
  hasListUnsubscribe?: boolean;
  has_list_unsubscribe?: boolean;
  isAutoSubmitted?: boolean;
  is_auto_submitted?: boolean;
  hasThreadHeaders?: boolean;
  has_thread_headers?: boolean;
  isAiOrigin?: boolean;
  is_ai_origin?: boolean;
  senderVerified?: boolean | null;
  sender_verified?: boolean | null;
  auth?: TransportAuthInput | null;
  trustedSenders?: string[];
  trusted_senders?: string[];
  knownCorrespondents?: string[];
  known_correspondents?: string[];
}

export interface EmlOptions {
  defaultAuth?: AssumedAuth;
  default_auth?: AssumedAuth;
  trustedSenders?: string[];
  trusted_senders?: string[];
  knownCorrespondents?: string[];
  known_correspondents?: string[];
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
