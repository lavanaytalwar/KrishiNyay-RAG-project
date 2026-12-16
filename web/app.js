const UI_LANGUAGE_KEY = "krishinyay-ui-language";
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

const COPY = {
  hinglish: {
    skipLink: "Seedha main content par jaayein",
    brandTagline: "Kisano ka jaankari saathi",
    chatNav: "Sawaal poochhein",
    aboutNav: "Technical / About",
    serviceKicker: "Sarkari sources se verified jaankari",
    chatTitle: "Namaste! Aaj aapko kis baat ki jaankari chahiye?",
    chatIntro: "Yojana, fasal bima, KCC, mandi bhav ya mausam ke baare mein Hindi, Hinglish ya English mein poochhein.",
    trustNote: "Jawab ke saath official source aur live data ka samay bhi dikhaya jayega.",
    quickEyebrow: "Jaldi shuru karein",
    quickTitle: "Aam sawaal",
    conversationTitle: "Aapki baatcheet",
    conversationReady: "Sawaal likhein — hum pehle source check karenge.",
    newChat: "Nayi chat",
    questionLabel: "Apna sawaal likhein",
    questionPlaceholder: "Jaise: PM-KISAN ke liye kaun eligible hai?",
    askButton: "Poochhein",
    composerHelp: "Enter se bhejein · Shift + Enter se nayi line",
    privacyNotice: "Privacy: Aadhaar, bank, phone ya doosri personal details yahan na likhein.",
    disclaimer: "Zaroori faisla lene se pehle linked official portal par latest rules dobara check karein.",
    backToChat: "← Chat par wapas",
    aboutEyebrow: "College project · Technical details",
    aboutTitle: "KrishiNyay kaise bharosemand jawab banata hai",
    aboutIntro: "Farmer ke liye interface simple hai; reviewer ke liye workflow, retrieval, validation aur runtime details yahan ek jagah hain.",
    refreshTechnical: "Details refresh karein",
    howEyebrow: "Evidence-first design",
    howTitle: "Ek sawaal ka safar",
    howIntro: "System current data aur document-based jaankari ko alag rakhta hai.",
    flowUnderstandTitle: "Sawaal samjho",
    flowUnderstandText: "Language, intent aur zaroori details identify hoti hain.",
    flowRouteTitle: "Sahi raasta chuno",
    flowRouteText: "Static scheme RAG ya allowlisted weather, mandi aur PM-KISAN flow.",
    flowVerifyTitle: "Evidence verify karo",
    flowVerifyText: "Source type, relevance, freshness aur numeric claims check hote hain.",
    flowAnswerTitle: "Saaf jawab do",
    flowAnswerText: "Accepted evidence ke baad citation ke saath answer banta hai.",
    trustEyebrow: "Trust and safety",
    trustTitle: "Source aur conversation policy",
    staticTitle: "Static RAG",
    staticText: "Government documents par hybrid MiniLM + lexical retrieval, page aur section provenance ke saath.",
    liveTitle: "Live data",
    liveText: "Weather aur mandi numbers verified tool output se seedhe dikhte hain; LLM unhe rewrite nahi karta.",
    stateTitle: "Server-owned state",
    stateText: "Typed LangGraph state local SQLite mein rehta hai; browser workflow state control nahi kar sakta.",
    roadmapEyebrow: "Three-phase roadmap",
    roadmapTitle: "Project progress",
    resultsEyebrow: "Measured validation",
    resultsTitle: "Evaluation aur quality gates",
    technicalWaiting: "Page kholne par load hoga",
    showValidation: "Saare validation gates dekhein",
    runtimeEyebrow: "Local runtime",
    runtimeTitle: "System health aur configuration",
    limitationsTitle: "Current limitations",
    apiTitle: "Optional live API setup",
    adminSummary: "Local admin: official document ingest",
    adminIntro: "Sirf trusted local setup mein cleaned official text ko index karein.",
    ingestTitleLabel: "Document title",
    ingestUrlLabel: "Official URL",
    ingestTokenLabel: "Admin token",
    categoryLabel: "Category",
    stateLabel: "State",
    docTypeLabel: "Document type",
    documentTextLabel: "Cleaned document text",
    indexDocument: "Document index karein",
    ingestUnavailable: "Configuration check hone ke baad local ingest status dikhega.",
    initialGreeting: "Namaste! Main official sources check karke jawab dunga.",
    initialGreetingDetail: "Upar ka koi aam sawaal chunein ya neeche apna sawaal likhein.",
    working: "Sarkari sources check ho rahe hain…",
    workingStatus: "Jawab taiyar ho raha hai…",
    userLabel: "Aap",
    assistantLabel: "KrishiNyay",
    answerLabel: "Jawab",
    verified: "Evidence checked",
    notVerified: "Verification incomplete",
    clarification: "Thodi aur jaankari chahiye",
    abstention: "Safe response",
    errorLabel: "Abhi jawab nahi mil saka",
    eligibility: "Eligibility",
    documents: "Zaroori documents",
    nextSteps: "Agla kya karein",
    warnings: "Dhyan rakhein",
    nextAction: "Sabse agla step",
    liveData: "Current live details",
    observedAt: "Data time",
    reportDate: "Report ki tareekh",
    freshness: "Freshness",
    officialSources: "Official sources",
    openOfficial: "Official source kholein",
    pageLabel: "Page",
    sourceUnavailable: "Source link available nahi hai",
    howChecked: "Yeh jawab kaise check hua",
    routeLabel: "Route",
    intentLabel: "Intent",
    transitionLabel: "Conversation",
    evidenceLabel: "Evidence",
    nodesLabel: "Workflow steps",
    errorsLabel: "Safe error codes",
    rateLimit: "Bahut requests aa gayi hain. Thodi der baad dobara koshish karein.",
    backendUnavailable: "Service abhi taiyar nahi hai. Thodi der baad dobara koshish karein.",
    genericError: "Abhi jawab nahi mil saka. Internet ya backend connection check karke dobara koshish karein.",
    deletingChat: "Purani chat clear ho rahi hai…",
    chatReset: "Nayi chat shuru ho gayi.",
    resetError: "Purani chat server par clear nahi ho saki. Dobara koshish karein.",
    technicalLoading: "Technical details load ho rahi hain…",
    technicalLoaded: "Current details loaded",
    technicalError: "Kuch runtime details abhi available nahi hain.",
    noMetrics: "Evaluation metrics available nahi hain.",
    noValidation: "Validation details available nahi hain.",
    adminEnabled: "Local ingest enabled hai.",
    adminDisabled: "Local ingest disabled hai. Trusted local environment mein ENABLE_LIVE_INGEST=true set karein.",
    ingestWorking: "Document index ho raha hai…",
    ingestSuccess: "Document index ho gaya",
    ingestFailed: "Document index nahi ho saka.",
    quickScheme: "Scheme eligibility",
    quickPmkisan: "PM-KISAN paisa",
    quickInsurance: "Fasal bima claim",
    quickKcc: "Kisan Credit Card",
    quickMandi: "Aaj ka mandi bhav",
    quickWeather: "Mausam aur spraying",
    roadmapPhase1: "Evidence-first backend",
    roadmapPhase1Text: "Typed LangGraph, SQLite state, retrieval, live tools, citations aur claim gates.",
    roadmapPhase2: "Farmer-first frontend",
    roadmapPhase2Text: "Chat-first bilingual UI, accessible mobile layout aur simple source transparency.",
    roadmapPhase3: "Public Render deployment",
    roadmapPhase3Text: "Gemini-backed public demo, secure backend secret aur tested local fallback.",
    complete: "Complete",
    current: "Current phase",
    next: "Next",
  },
  english: {
    skipLink: "Skip to main content",
    brandTagline: "A trusted information partner for farmers",
    chatNav: "Ask a question",
    aboutNav: "Technical / About",
    serviceKicker: "Verified with official sources",
    chatTitle: "Hello! What information can we help you find today?",
    chatIntro: "Ask about schemes, crop insurance, KCC, mandi prices, or weather in Hindi, Hinglish, or English.",
    trustNote: "Every response can show its official source and the observation time for live data.",
    quickEyebrow: "Start quickly",
    quickTitle: "Common questions",
    conversationTitle: "Your conversation",
    conversationReady: "Enter a question — official evidence is checked first.",
    newChat: "New chat",
    questionLabel: "Enter your question",
    questionPlaceholder: "For example: Who is eligible for PM-KISAN?",
    askButton: "Ask",
    composerHelp: "Press Enter to send · Shift + Enter for a new line",
    privacyNotice: "Privacy: do not enter Aadhaar, bank, phone, or other personal details.",
    disclaimer: "Before making an important decision, verify the latest rules on the linked official portal.",
    backToChat: "← Back to chat",
    aboutEyebrow: "College project · Technical details",
    aboutTitle: "How KrishiNyay prepares trustworthy answers",
    aboutIntro: "The farmer experience stays simple while workflow, retrieval, validation, and runtime details remain available here for reviewers.",
    refreshTechnical: "Refresh details",
    howEyebrow: "Evidence-first design",
    howTitle: "The journey of a question",
    howIntro: "The system keeps current data separate from document-based knowledge.",
    flowUnderstandTitle: "Understand the question",
    flowUnderstandText: "Identify language, intent, and required details.",
    flowRouteTitle: "Choose the right route",
    flowRouteText: "Use static scheme RAG or an allowlisted weather, mandi, or PM-KISAN flow.",
    flowVerifyTitle: "Verify evidence",
    flowVerifyText: "Check source type, relevance, freshness, and numeric claims.",
    flowAnswerTitle: "Give a clear answer",
    flowAnswerText: "Prepare the answer with citations only after evidence is accepted.",
    trustEyebrow: "Trust and safety",
    trustTitle: "Source and conversation policy",
    staticTitle: "Static RAG",
    staticText: "Hybrid MiniLM and lexical retrieval over government documents with page and section provenance.",
    liveTitle: "Live data",
    liveText: "Verified tool output displays weather and mandi numbers directly; an LLM never rewrites them.",
    stateTitle: "Server-owned state",
    stateText: "Typed LangGraph state stays in local SQLite; the browser cannot control workflow state.",
    roadmapEyebrow: "Three-phase roadmap",
    roadmapTitle: "Project progress",
    resultsEyebrow: "Measured validation",
    resultsTitle: "Evaluation and quality gates",
    technicalWaiting: "Loads when this page opens",
    showValidation: "View every validation gate",
    runtimeEyebrow: "Local runtime",
    runtimeTitle: "System health and configuration",
    limitationsTitle: "Current limitations",
    apiTitle: "Optional live API setup",
    adminSummary: "Local admin: official document ingest",
    adminIntro: "Index cleaned official text only in a trusted local setup.",
    ingestTitleLabel: "Document title",
    ingestUrlLabel: "Official URL",
    ingestTokenLabel: "Admin token",
    categoryLabel: "Category",
    stateLabel: "State",
    docTypeLabel: "Document type",
    documentTextLabel: "Cleaned document text",
    indexDocument: "Index document",
    ingestUnavailable: "Local ingest status appears after configuration is checked.",
    initialGreeting: "Hello! I will check official sources before answering.",
    initialGreetingDetail: "Choose a common question above or enter your own question below.",
    working: "Checking official sources…",
    workingStatus: "Preparing a grounded answer…",
    userLabel: "You",
    assistantLabel: "KrishiNyay",
    answerLabel: "Answer",
    verified: "Evidence checked",
    notVerified: "Verification incomplete",
    clarification: "A little more information is needed",
    abstention: "Safe response",
    errorLabel: "An answer is not available right now",
    eligibility: "Eligibility",
    documents: "Required documents",
    nextSteps: "What to do next",
    warnings: "Important cautions",
    nextAction: "Immediate next action",
    liveData: "Current live details",
    observedAt: "Data time",
    reportDate: "Report date",
    freshness: "Freshness",
    officialSources: "Official sources",
    openOfficial: "Open official source",
    pageLabel: "Page",
    sourceUnavailable: "No source link is available",
    howChecked: "How this answer was checked",
    routeLabel: "Route",
    intentLabel: "Intent",
    transitionLabel: "Conversation",
    evidenceLabel: "Evidence",
    nodesLabel: "Workflow steps",
    errorsLabel: "Safe error codes",
    rateLimit: "The request limit has been reached. Please try again later.",
    backendUnavailable: "The service is still getting ready. Please try again shortly.",
    genericError: "An answer is not available right now. Check the connection and try again.",
    deletingChat: "Clearing the previous chat…",
    chatReset: "A new chat has started.",
    resetError: "The previous chat could not be cleared from the server. Please try again.",
    technicalLoading: "Loading technical details…",
    technicalLoaded: "Current details loaded",
    technicalError: "Some runtime details are currently unavailable.",
    noMetrics: "Evaluation metrics are unavailable.",
    noValidation: "Validation details are unavailable.",
    adminEnabled: "Local ingest is enabled.",
    adminDisabled: "Local ingest is disabled. Set ENABLE_LIVE_INGEST=true in a trusted local environment.",
    ingestWorking: "Indexing the document…",
    ingestSuccess: "Document indexed",
    ingestFailed: "The document could not be indexed.",
    quickScheme: "Scheme eligibility",
    quickPmkisan: "PM-KISAN payment",
    quickInsurance: "Crop insurance claim",
    quickKcc: "Kisan Credit Card",
    quickMandi: "Today's mandi price",
    quickWeather: "Weather and spraying",
    roadmapPhase1: "Evidence-first backend",
    roadmapPhase1Text: "Typed LangGraph, SQLite state, retrieval, live tools, citations, and claim gates.",
    roadmapPhase2: "Farmer-first frontend",
    roadmapPhase2Text: "Chat-first bilingual UI, accessible mobile layout, and simple source transparency.",
    roadmapPhase3: "Public Render deployment",
    roadmapPhase3Text: "Gemini-backed public demo, secure backend secret, and tested local fallback.",
    complete: "Complete",
    current: "Current phase",
    next: "Next",
  },
};

const QUICK_ACTIONS = [
  {
    icon: "🌾",
    label: "quickScheme",
    hinglish: "PM-KISAN ke liye kaun eligible hai?",
    english: "Who is eligible for PM-KISAN?",
  },
  {
    icon: "₹",
    label: "quickPmkisan",
    hinglish: "PM-KISAN mein kitne paise milte hain?",
    english: "How much money does PM-KISAN pay per year?",
  },
  {
    icon: "☂",
    label: "quickInsurance",
    hinglish: "PMFBY claim kaise karein?",
    english: "How do I file a PMFBY claim?",
  },
  {
    icon: "KCC",
    label: "quickKcc",
    hinglish: "Kisan Credit Card ke liye kaise apply karein?",
    english: "How do I apply for a Kisan Credit Card?",
  },
  {
    icon: "↗",
    label: "quickMandi",
    hinglish: "Aaj soybean ka mandi bhav kya hai?",
    english: "What is today's soybean mandi price?",
  },
  {
    icon: "☁",
    label: "quickWeather",
    hinglish: "Kal Pune mein baarish hogi kya, spraying karu?",
    english: "Will it rain in Pune tomorrow, and should I spray?",
  },
];

const CLARIFICATION_SUGGESTIONS = {
  location: ["Pune", "Nashik", "Nagpur"],
  district: ["Nashik", "Pune", "Nagpur"],
  market: ["Lasalgaon", "Pune", "Nagpur"],
  commodity: ["Soyabean", "Pyaaz", "Gehu"],
  scheme: ["PM-KISAN", "PMFBY", "Kisan Credit Card"],
  crop: ["Soyabean", "Gehu", "Kapas"],
  season: ["Kharif", "Rabi"],
  state: ["Maharashtra", "Punjab", "Uttar Pradesh"],
};

const state = {
  language: readLanguagePreference(),
  conversationId: createClientConversationId(),
  isSubmitting: false,
  messageCount: 0,
  technicalLoading: false,
  technicalLoaded: false,
  demoConfig: null,
  health: null,
};

const pages = {
  chat: document.querySelector("#page-chat"),
  about: document.querySelector("#page-about"),
};
const routeLinks = document.querySelectorAll("[data-route]");
const languageButtons = document.querySelectorAll("[data-language]");
const quickActions = document.querySelector("#quickActions");
const messages = document.querySelector("#messages");
const queryForm = document.querySelector("#queryForm");
const questionInput = document.querySelector("#questionInput");
const sendButton = document.querySelector("#sendButton");
const newChatButton = document.querySelector("#newChatButton");
const conversationStatus = document.querySelector("#conversationStatus");
const metricsGrid = document.querySelector("#metricsGrid");
const validationList = document.querySelector("#validationList");
const healthGrid = document.querySelector("#healthGrid");
const limitationsList = document.querySelector("#limitationsList");
const apiGuide = document.querySelector("#apiGuide");
const technicalLoadState = document.querySelector("#technicalLoadState");
const refreshTechnical = document.querySelector("#refreshTechnical");
const roadmapGrid = document.querySelector("#roadmapGrid");
const adminSection = document.querySelector("#adminSection");
const ingestForm = document.querySelector("#ingestForm");
const ingestResult = document.querySelector("#ingestResult");
const ingestButton = document.querySelector("#ingestButton");

function readLanguagePreference() {
  try {
    return localStorage.getItem(UI_LANGUAGE_KEY) === "english" ? "english" : "hinglish";
  } catch (_error) {
    return "hinglish";
  }
}

function saveLanguagePreference(language) {
  try {
    localStorage.setItem(UI_LANGUAGE_KEY, language);
  } catch (_error) {
    // The preference is optional; the interface still works without storage.
  }
}

function createClientConversationId() {
  const randomPart = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return `web-${randomPart}`;
}

function t(key) {
  return COPY[state.language][key] || COPY.english[key] || key;
}

function element(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function safeExternalUrl(value) {
  if (!value) return null;
  try {
    const parsed = new URL(String(value));
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch (_error) {
    return null;
  }
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function formatValue(value) {
  if (Array.isArray(value)) return value.map((item) => String(item)).join(", ");
  if (value && typeof value === "object") return JSON.stringify(value);
  if (value === null || value === undefined || value === "") return "—";
  return String(value);
}

function cleanAnswerText(value) {
  return String(value || "")
    .replace(/\s*\[ev_[A-Za-z0-9_-]+\]/g, "")
    .replace(/\s+([,.!?])/g, "$1")
    .trim();
}

function humanizeKey(key) {
  const labels = {
    portal_url: state.language === "hinglish" ? "Official portal" : "Official portal",
    required_identifiers: state.language === "hinglish" ? "Zaroori details" : "Required details",
    location: state.language === "hinglish" ? "Jagah" : "Location",
    district: state.language === "hinglish" ? "Zila" : "District",
    market: state.language === "hinglish" ? "Mandi" : "Market",
    commodity: state.language === "hinglish" ? "Fasal / commodity" : "Commodity",
    temperature_c: state.language === "hinglish" ? "Temperature" : "Temperature",
    precipitation_probability: state.language === "hinglish" ? "Baarish chance" : "Rain chance",
    wind_speed_kmph: state.language === "hinglish" ? "Hawa ki speed" : "Wind speed",
    min_price: state.language === "hinglish" ? "Minimum bhav" : "Minimum price",
    modal_price: state.language === "hinglish" ? "Aam bhav" : "Modal price",
    max_price: state.language === "hinglish" ? "Maximum bhav" : "Maximum price",
    price_date: state.language === "hinglish" ? "Bhav ki date" : "Price date",
    reported_price: state.language === "hinglish" ? "Reported bhav" : "Reported price",
    arrival_date: state.language === "hinglish" ? "Report ki tareekh" : "Report date",
    variety: state.language === "hinglish" ? "Kism" : "Variety",
    state: state.language === "hinglish" ? "Rajya" : "State",
    source_url: state.language === "hinglish" ? "Official report" : "Official report",
  };
  if (labels[key]) return labels[key];
  return String(key)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function applyLanguage(language, { persist = true } = {}) {
  state.language = language === "english" ? "english" : "hinglish";
  document.documentElement.lang = state.language === "hinglish" ? "hi-Latn" : "en";
  if (persist) saveLanguagePreference(state.language);

  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    node.setAttribute("placeholder", t(node.dataset.i18nPlaceholder));
  });
  languageButtons.forEach((button) => {
    const selected = button.dataset.language === state.language;
    button.setAttribute("aria-pressed", String(selected));
  });

  renderQuickActions();
  renderRoadmap();
  if (state.messageCount === 0) renderEmptyConversation();
  if (state.technicalLoaded) renderTechnicalData();
}

function renderQuickActions() {
  quickActions.replaceChildren();
  QUICK_ACTIONS.forEach((item) => {
    const button = element("button", "quick-action");
    button.type = "button";
    button.dataset.question = item[state.language];
    const icon = element("span", "quick-icon", item.icon);
    icon.setAttribute("aria-hidden", "true");
    const copy = element("span", "quick-copy");
    copy.append(element("strong", "", t(item.label)), element("small", "", item[state.language]));
    button.append(icon, copy);
    button.addEventListener("click", () => askQuestion(button.dataset.question));
    quickActions.append(button);
  });
}

function renderRoadmap() {
  const phases = [
    { number: "01", status: "complete", title: "roadmapPhase1", text: "roadmapPhase1Text" },
    { number: "02", status: "complete", title: "roadmapPhase2", text: "roadmapPhase2Text" },
    { number: "03", status: "complete", title: "roadmapPhase3", text: "roadmapPhase3Text" },
  ];
  roadmapGrid.replaceChildren();
  phases.forEach((phase) => {
    const card = element("article", `roadmap-card roadmap-${phase.status}`);
    const top = element("div", "roadmap-top");
    top.append(element("span", "roadmap-number", phase.number), element("span", "status-pill", t(phase.status)));
    card.append(top, element("h3", "", t(phase.title)), element("p", "", t(phase.text)));
    roadmapGrid.append(card);
  });
}

function renderEmptyConversation() {
  messages.replaceChildren();
  const article = element("article", "message assistant welcome-message");
  const avatar = element("div", "message-avatar assistant-avatar", "K");
  avatar.setAttribute("aria-hidden", "true");
  const bubble = element("div", "message-bubble");
  bubble.append(element("strong", "message-title", t("initialGreeting")), element("p", "", t("initialGreetingDetail")));
  article.append(avatar, bubble);
  messages.append(article);
  conversationStatus.textContent = t("conversationReady");
}

function addUserMessage(text) {
  const article = element("article", "message user");
  article.setAttribute("aria-label", t("userLabel"));
  const avatar = element("div", "message-avatar user-avatar", state.language === "hinglish" ? "A" : "Y");
  avatar.setAttribute("aria-hidden", "true");
  const bubble = element("div", "message-bubble");
  bubble.append(element("p", "answer-summary", text));
  article.append(avatar, bubble);
  messages.append(article);
  state.messageCount += 1;
  scrollToLatestMessage(article);
}

function addLoadingMessage() {
  const article = element("article", "message assistant loading-message");
  const avatar = element("div", "message-avatar assistant-avatar", "K");
  avatar.setAttribute("aria-hidden", "true");
  const bubble = element("div", "message-bubble");
  bubble.append(element("span", "loading-dot"), element("p", "", t("working")));
  article.append(avatar, bubble);
  messages.append(article);
  scrollToLatestMessage(article);
  return article;
}

function scrollToLatestMessage(article) {
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function responseLabel(data) {
  if (data.answer_kind === "clarification") return t("clarification");
  if (data.answer_kind === "abstention") return t("abstention");
  if (data.answer_kind === "error" || data.status === "failed") return t("errorLabel");
  return t("answerLabel");
}

function appendAnswerSection(parent, titleKey, items, className = "") {
  if (!Array.isArray(items) || items.length === 0) return;
  const section = element("section", `answer-section ${className}`.trim());
  section.append(element("h3", "", t(titleKey)));
  const list = element("ul");
  items.forEach((item) => {
    const text = typeof item === "string" ? item : item?.text;
    if (text) list.append(element("li", "", text));
  });
  if (list.childElementCount > 0) {
    section.append(list);
    parent.append(section);
  }
}

// Internal bookkeeping fields that farmers do not need to read.
const HIDDEN_LIVE_FIELDS = new Set(["age_days", "is_today", "records_returned", "status"]);

function formatPrice(value, unit) {
  const amount = Number(value);
  if (!Number.isFinite(amount)) return formatValue(value);
  const perUnit = String(unit || "").replace(/^rs\.?\s*\/\s*/i, "").trim();
  return `₹${amount.toLocaleString("en-IN")}${perUnit ? ` / ${perUnit.toLowerCase()}` : ""}`;
}

function appendLiveData(parent, toolResult, fetchedAt) {
  if (!toolResult || !toolResult.fields || Object.keys(toolResult.fields).length === 0) return;
  const fields = toolResult.fields;
  const section = element("section", "live-facts");
  const head = element("div", "live-facts-head");
  // An older dated report shows its date rather than a "fresh" badge.
  const pillText = fields.is_today === false && fields.arrival_date
    ? `${t("reportDate")}: ${fields.arrival_date}`
    : `${t("freshness")}: ${toolResult.freshness_status || "unknown"}`;
  head.append(element("h3", "", t("liveData")), element("span", "freshness-pill", pillText));
  section.append(head);

  const grid = element("dl", "fact-grid");
  Object.entries(fields).forEach(([key, rawValue]) => {
    if (HIDDEN_LIVE_FIELDS.has(key) || key === "price_unit" && fields.reported_price !== undefined) return;
    if (Array.isArray(rawValue) && rawValue.length === 0) return;
    if (key === "report_url" && fields.source_url) return;
    const item = element("div", "fact-item");
    item.append(element("dt", "", humanizeKey(key)));
    const url = key.endsWith("url") ? safeExternalUrl(rawValue) : null;
    const value = url
      ? element("a", "fact-link", t("openOfficial"))
      : element("dd", "", key === "reported_price" ? formatPrice(rawValue, fields.price_unit) : formatValue(rawValue));
    if (url) {
      value.href = url;
      value.target = "_blank";
      value.rel = "noopener noreferrer";
      const wrapper = element("dd");
      wrapper.append(value);
      item.append(wrapper);
    } else {
      const unit = toolResult.units?.[key];
      if (unit && key !== "reported_price" && value.textContent !== "—") value.textContent = `${value.textContent} ${unit}`;
      item.append(value);
    }
    grid.append(item);
  });
  section.append(grid);
  section.append(element("p", "observation-time", `${t("observedAt")}: ${formatDate(fetchedAt || toolResult.observed_at)}`));
  parent.append(section);
}

function combinedSources(data) {
  const byEvidence = new Map();
  (data.sources || []).forEach((source, index) => {
    const key = source.evidence_id || source.chunk_id || `source-${index}`;
    byEvidence.set(key, { ...source });
  });
  (data.citations || []).forEach((citation, index) => {
    const key = citation.evidence_id || citation.citation_id || `citation-${index}`;
    byEvidence.set(key, { ...(byEvidence.get(key) || {}), ...citation });
  });
  return Array.from(byEvidence.values());
}

function appendSources(parent, data) {
  const sources = combinedSources(data);
  if (sources.length === 0) return;
  const details = element("details", "response-details source-details");
  const summary = element("summary");
  summary.append(element("span", "", t("officialSources")), element("span", "detail-count", String(sources.length)));
  details.append(summary);
  const list = element("div", "source-list");

  sources.forEach((source, index) => {
    const card = element("article", "source-card");
    const title = source.label || source.display || source.source || `${t("officialSources")} ${index + 1}`;
    card.append(element("h4", "", title));
    const metaParts = [];
    if (source.doc_type || source.category) metaParts.push(source.doc_type || source.category);
    if (source.page) metaParts.push(`${t("pageLabel")} ${source.page}`);
    if (source.section) metaParts.push(source.section);
    if (source.state) metaParts.push(source.state);
    if (metaParts.length) card.append(element("p", "source-meta", metaParts.join(" · ")));
    if (source.text) card.append(element("p", "source-excerpt", String(source.text).slice(0, 520)));
    const url = safeExternalUrl(source.source_url || source.url);
    if (url) {
      const link = element("a", "source-link", t("openOfficial"));
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      card.append(link);
    } else {
      card.append(element("span", "source-unavailable", t("sourceUnavailable")));
    }
    list.append(card);
  });
  details.append(list);
  parent.append(details);
}

function appendTechnicalTrace(parent, data) {
  const details = element("details", "response-details trace-details");
  details.append(element("summary", "", t("howChecked")));
  const grid = element("dl", "trace-grid");
  const rows = [
    [t("routeLabel"), data.route],
    [t("intentLabel"), data.effective_intent || data.intent],
    [t("transitionLabel"), data.transition || data.workflow_state],
    [t("evidenceLabel"), data.evidence_verified ? t("verified") : t("notVerified")],
  ];
  rows.forEach(([label, value]) => {
    if (!value) return;
    const item = element("div");
    item.append(element("dt", "", label), element("dd", "", value));
    grid.append(item);
  });
  details.append(grid);

  if (Array.isArray(data.node_trace) && data.node_trace.length) {
    details.append(element("h4", "trace-subtitle", t("nodesLabel")));
    const list = element("ol", "node-list");
    data.node_trace.forEach((event) => {
      const duration = Number.isFinite(Number(event.duration_ms)) ? ` · ${Math.round(Number(event.duration_ms))} ms` : "";
      list.append(element("li", "", `${event.node_name || "node"}: ${event.status || "unknown"}${duration}`));
    });
    details.append(list);
  }

  if (Array.isArray(data.errors) && data.errors.length) {
    details.append(element("h4", "trace-subtitle", t("errorsLabel")));
    const codes = element("p", "error-codes", data.errors.map((error) => error.code).filter(Boolean).join(", "));
    details.append(codes);
  }
  parent.append(details);
}

function appendClarificationSuggestions(parent, missingFields) {
  if (!Array.isArray(missingFields) || missingFields.length === 0) return;
  const suggestions = CLARIFICATION_SUGGESTIONS[missingFields[0]] || [];
  if (!suggestions.length) return;
  const row = element("div", "clarification-suggestions");
  suggestions.forEach((suggestion) => {
    const button = element("button", "suggestion-chip", suggestion);
    button.type = "button";
    button.addEventListener("click", () => askQuestion(suggestion));
    row.append(button);
  });
  parent.append(row);
}

function addAssistantResponse(data) {
  const kind = data.answer_kind || "generated";
  const article = element("article", `message assistant response-${kind}`);
  article.setAttribute("aria-label", t("assistantLabel"));
  const avatar = element("div", "message-avatar assistant-avatar", "K");
  avatar.setAttribute("aria-hidden", "true");
  const bubble = element("div", "message-bubble response-bubble");

  const responseHead = element("div", "response-head");
  responseHead.append(element("span", `response-kind kind-${kind}`, responseLabel(data)));
  if (kind !== "clarification") {
    responseHead.append(element("span", data.evidence_verified ? "verified-pill" : "unverified-pill", data.evidence_verified ? t("verified") : t("notVerified")));
  }
  bubble.append(responseHead, element("p", "answer-summary", cleanAnswerText(data.answer) || t("genericError")));

  const structured = data.structured_answer || {};
  appendAnswerSection(bubble, "eligibility", structured.eligibility);
  appendAnswerSection(bubble, "documents", structured.documents);
  appendAnswerSection(bubble, "nextSteps", structured.steps, "steps-section");
  if (structured.next_action?.text) appendAnswerSection(bubble, "nextAction", [structured.next_action], "next-action-section");
  appendAnswerSection(bubble, "warnings", structured.warnings, "warning-section");
  if (kind !== "clarification") appendLiveData(bubble, data.tool_result, data.fetched_at);
  if (kind === "clarification") appendClarificationSuggestions(bubble, data.missing_fields);
  appendSources(bubble, data);
  appendTechnicalTrace(bubble, data);

  article.append(avatar, bubble);
  messages.append(article);
  state.messageCount += 1;
  scrollToLatestMessage(article);
}

function addErrorResponse(message) {
  addAssistantResponse({
    answer: message,
    answer_kind: "error",
    status: "failed",
    evidence_verified: false,
    errors: [],
    node_trace: [],
  });
}

function setBusy(busy) {
  state.isSubmitting = busy;
  sendButton.disabled = busy;
  newChatButton.disabled = busy;
  questionInput.disabled = busy;
  messages.setAttribute("aria-busy", String(busy));
  quickActions.querySelectorAll("button").forEach((button) => {
    button.disabled = busy;
  });
  const label = sendButton.querySelector("[data-i18n]");
  if (label) label.textContent = busy ? t("workingStatus") : t("askButton");
  conversationStatus.textContent = busy ? t("workingStatus") : t("conversationReady");
}

async function responseErrorMessage(response) {
  if (response.status === 429) return t("rateLimit");
  if (response.status === 503) return t("backendUnavailable");
  return t("genericError");
}

async function askQuestion(rawQuestion) {
  const question = String(rawQuestion || "").replace(/\s+/g, " ").trim();
  if (state.isSubmitting || question.length < 2) return;

  if (state.messageCount === 0) messages.replaceChildren();
  addUserMessage(question);
  questionInput.value = "";
  setBusy(true);
  const loadingMessage = addLoadingMessage();

  try {
    const response = await fetch("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: state.conversationId }),
    });
    if (!response.ok) throw new Error(await responseErrorMessage(response));
    const data = await response.json();
    if (UUID_PATTERN.test(data.conversation_id || "")) state.conversationId = data.conversation_id;
    loadingMessage.remove();
    addAssistantResponse(data);
  } catch (error) {
    loadingMessage.remove();
    const safeMessage = error instanceof Error && Object.values(COPY[state.language]).includes(error.message)
      ? error.message
      : t("genericError");
    addErrorResponse(safeMessage);
  } finally {
    setBusy(false);
    questionInput.focus();
  }
}

async function startNewChat() {
  if (state.isSubmitting) return;
  newChatButton.disabled = true;
  conversationStatus.textContent = t("deletingChat");
  try {
    if (UUID_PATTERN.test(state.conversationId)) {
      const response = await fetch(`/conversations/${encodeURIComponent(state.conversationId)}`, { method: "DELETE" });
      if (!response.ok) throw new Error("delete_failed");
    }
    state.conversationId = createClientConversationId();
    state.messageCount = 0;
    renderEmptyConversation();
    conversationStatus.textContent = t("chatReset");
    questionInput.value = "";
    questionInput.focus();
  } catch (_error) {
    conversationStatus.textContent = t("resetError");
  } finally {
    newChatButton.disabled = false;
  }
}

function normalizeRoute(rawRoute) {
  const route = String(rawRoute || "").toLowerCase();
  if (["about", "knowledge", "ingest", "system"].includes(route)) return "about";
  return "chat";
}

function setRoute(rawRoute, { focus = true } = {}) {
  const route = normalizeRoute(rawRoute);
  Object.entries(pages).forEach(([name, page]) => {
    const selected = name === route;
    page.hidden = !selected;
    page.classList.toggle("active", selected);
  });
  routeLinks.forEach((link) => {
    const selected = normalizeRoute(link.dataset.route) === route;
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (route === "about") loadTechnicalData();
  if (focus) {
    const heading = pages[route].querySelector("h1");
    window.requestAnimationFrame(() => heading?.focus({ preventScroll: true }));
  }
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("request_failed");
  return response.json();
}

function renderMetrics(config) {
  const capabilities = Array.isArray(config?.recent_capabilities) ? config.recent_capabilities : [];
  metricsGrid.replaceChildren();
  if (!capabilities.length) {
    metricsGrid.append(element("p", "empty-note", t("noMetrics")));
    return;
  }
  capabilities.slice(-6).forEach((item) => {
    const card = element("article", "metric-card");
    card.append(element("span", "metric-phase", item.phase || "Validation"));
    card.append(element("strong", "metric-value", item.metric || "Passed"));
    card.append(element("h3", "", item.title || "Quality gate"));
    if (item.summary) card.append(element("p", "", item.summary));
    metricsGrid.append(card);
  });
}

function renderValidation(config) {
  const gates = Array.isArray(config?.validation_gates) ? config.validation_gates : [];
  validationList.replaceChildren();
  if (!gates.length) {
    validationList.append(element("p", "empty-note", t("noValidation")));
    return;
  }
  gates.forEach((gate) => {
    const card = element("article", "validation-item");
    card.append(element("span", "validation-pass", "Passed"));
    card.append(element("strong", "", gate.name || "Validation gate"));
    if (gate.result) card.append(element("p", "", gate.result));
    if (gate.command) card.append(element("code", "", gate.command));
    validationList.append(card);
  });
}

function renderHealth(health, config) {
  const liveData = health?.live_data || {};
  const readiness = health?.readiness || {};
  const rows = [
    ["Status", health?.status],
    ["Workflow", health?.workflow],
    ["Checkpoint", health?.workflow_checkpoint],
    ["Indexed chunks", health?.total_chunks],
    ["Embedding", health?.embedding_backend],
    ["Retrieval", health?.retrieval_mode],
    ["LLM provider", health?.llm_provider],
    ["Hosting", config?.demo_hosting],
    ["Public demo", health?.demo_public ? "enabled" : "local mode"],
    ["Weather", liveData.weather_provider],
    ["Mandi API", liveData.mandi_api_configured ? "configured" : "needs optional key"],
    ["OCR", readiness.ocr_ready ? "ready" : "needs setup"],
  ];
  healthGrid.replaceChildren();
  rows.forEach(([label, value]) => {
    if (value === null || value === undefined || value === "") return;
    const card = element("article", "health-card");
    card.append(element("span", "", label), element("strong", "", value));
    healthGrid.append(card);
  });
  if (!healthGrid.childElementCount) healthGrid.append(element("p", "empty-note", t("technicalError")));
}

function renderLimitations(config) {
  const limitations = Array.isArray(config?.remaining_work) && config.remaining_work.length
    ? config.remaining_work
    : [
        "Indic OCR language packs remain optional for strict Hindi and regional scanned-PDF validation.",
        "Mandi prices require an optional Data.gov.in or Agmarknet API key.",
        "Ollama or another configured provider is optional; safe template fallback remains available.",
      ];
  limitationsList.replaceChildren();
  limitations.forEach((item) => limitationsList.append(element("li", "", item)));
}

function renderApiGuide(config) {
  const guide = config?.api_key_guide || {};
  apiGuide.replaceChildren();
  if (guide.provider) apiGuide.append(element("p", "", guide.provider));
  if (Array.isArray(guide.steps) && guide.steps.length) {
    const list = element("ol");
    guide.steps.forEach((step) => list.append(element("li", "", step)));
    apiGuide.append(list);
  }
  if (guide.env) apiGuide.append(element("code", "config-code", guide.env));
  if (guide.note) apiGuide.append(element("p", "api-note", guide.note));
  if (!apiGuide.childElementCount) {
    apiGuide.append(element("p", "", "DATA_GOV_IN_API_KEY or AGMARKNET_API_KEY is optional and must stay in the backend environment."));
  }
}

function updateAdminVisibility(health) {
  if (!health || health.demo_public) {
    adminSection.hidden = true;
    return;
  }
  adminSection.hidden = false;
  const enabled = Boolean(health.readiness?.live_ingest_enabled);
  ingestForm.querySelectorAll("input, textarea, button").forEach((control) => {
    control.disabled = !enabled;
  });
  ingestResult.textContent = enabled ? t("adminEnabled") : t("adminDisabled");
}

function renderTechnicalData() {
  renderMetrics(state.demoConfig);
  renderValidation(state.demoConfig);
  renderHealth(state.health, state.demoConfig);
  renderLimitations(state.demoConfig);
  renderApiGuide(state.demoConfig);
  updateAdminVisibility(state.health);
}

async function loadTechnicalData(force = false) {
  if (state.technicalLoading || (state.technicalLoaded && !force)) return;
  state.technicalLoading = true;
  technicalLoadState.textContent = t("technicalLoading");
  refreshTechnical.disabled = true;

  const [configResult, healthResult] = await Promise.allSettled([
    fetchJson("/demo-config"),
    fetchJson("/health"),
  ]);
  if (configResult.status === "fulfilled") state.demoConfig = configResult.value;
  if (healthResult.status === "fulfilled") state.health = healthResult.value;
  state.technicalLoaded = Boolean(state.demoConfig || state.health);
  state.technicalLoading = false;
  refreshTechnical.disabled = false;
  technicalLoadState.textContent = state.technicalLoaded ? t("technicalLoaded") : t("technicalError");
  renderTechnicalData();
}

async function submitIngest(event) {
  event.preventDefault();
  if (ingestButton.disabled) return;
  ingestResult.textContent = t("ingestWorking");
  ingestButton.disabled = true;
  const payload = {
    title: document.querySelector("#ingestTitleInput").value.trim(),
    url: document.querySelector("#ingestUrlInput").value.trim(),
    category: document.querySelector("#ingestCategoryInput").value.trim() || "scheme",
    state: document.querySelector("#ingestStateInput").value.trim() || "central",
    doc_type: document.querySelector("#ingestDocTypeInput").value.trim() || "Guidelines",
    text: document.querySelector("#ingestTextInput").value.trim(),
  };
  const token = document.querySelector("#ingestTokenInput").value.trim();
  const headers = { "Content-Type": "application/json" };
  if (token) headers["X-Ingest-Token"] = token;

  try {
    const response = await fetch("/ingest", {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error("ingest_failed");
    const data = await response.json();
    ingestResult.textContent = `${t("ingestSuccess")}: ${data.chunks_added} chunks (${data.doc_id}).`;
    ingestForm.reset();
  } catch (_error) {
    ingestResult.textContent = t("ingestFailed");
  } finally {
    ingestButton.disabled = false;
  }
}

queryForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (question.length < 2) {
    questionInput.reportValidity();
    return;
  }
  askQuestion(question);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    queryForm.requestSubmit();
  }
});

languageButtons.forEach((button) => {
  button.addEventListener("click", () => applyLanguage(button.dataset.language));
});
newChatButton.addEventListener("click", startNewChat);
refreshTechnical.addEventListener("click", () => loadTechnicalData(true));
ingestForm.addEventListener("submit", submitIngest);
window.addEventListener("hashchange", () => setRoute(window.location.hash.replace("#", "")));

if (!window.location.hash) window.history.replaceState(null, "", "#chat");
applyLanguage(state.language, { persist: false });
setRoute(window.location.hash.replace("#", ""), { focus: false });
