# Daemon RAG - Quick Reference API

**Ultra-compressed reference for LLM context windows. Function signatures and core logic only.**

---

## Core Entry Point

```python
# core/orchestrator.py
class DaemonOrchestrator:
    async def process_user_query(self, user_input: str, files=None, use_raw_mode=False, personality=None,
                                 use_agentic_search=False, *, stored_query=None) -> Tuple[str, dict]:
        """Programmatic entry (CLI/eval): prepare_prompt → generate (or agentic loop) → store → (text, debug_info).
        The web/GUI path runs the same stages from gui/handlers.handle_submit (streaming, agentic gate, post-response hooks)."""
        # flow: context_pipeline.build() → build_full_prompt(context) [system prompt + prompt_builder.build_prompt_from_context
        #       + ResponsePlanner after the gather] → _generate_response(flow) → _store_interaction(flow)
```

---

## Context Pipeline **[NEW 2026-01-23]**

```python
# core/context_pipeline.py
class ContextPipeline:
    async def build(user_input: str, files: List = None, use_raw_mode: bool = False,
                    personality: Optional[str] = None, conversation_history: Optional[List[Dict]] = None) -> ContextResult:
        """
        Pipeline: topics‖tone → files → intent → heavy_check → rewrite → stm → identity → thread
        Returns ContextResult with all processed components.

        Stages (latency-optimized 2026-05-18):
        1+2. Topic extraction + Tone detection (PARALLEL via asyncio.gather)
             Tone fast-path: <8 words + no crisis keywords → skip semantic embedding
        3. File processing (FileProcessor)
        4a. Intent classification (regex-first, <1ms) — MOVED BEFORE heavy topic [2026-05-18]
        4b. Heavy topic check — SKIPPED for CASUAL_SOCIAL, META_CONVERSATIONAL,
            and short (<12 word) non-crisis queries [2026-05-18]
        5. Query rewriting (LLM) — SKIPPED for <10 words and casual intents [2026-05-18]
        6. STM analysis (STMAnalyzer)
           - 24h time-windowed recent_memories slice (was: last 8 fixed)
           - Internally injects last 2 daily notes for cross-day recall disambiguation
           - Output now includes reference_type + temporal_facts fields
           6b. STM intent refinement (low-confidence intents upgraded) [NEW 2026-02-15]
        7. Identity injection (UserProfile)
        8. Thread context (memory_system)
        """

@dataclass
class ContextResult:
    processed_query: str          # Rewritten query (or original)
    original_query: str           # Always preserved
    tone_level: ToneLevel         # CRISIS/ELEVATED/CONCERN/CONVERSATIONAL
    tone_instructions: str        # Mode-specific guidelines
    topics: List[str]             # Extracted topics
    primary_topic: Optional[str]  # Main topic
    file_context: Optional[str]   # Processed files
    thread_context: Optional[Dict]# Thread metadata
    stm_summary: Optional[Dict]   # STM analysis
    identity_block: str           # User identity
    is_heavy_topic: bool          # Heavy topic flag
    extracted_facts: List[Dict]   # Inline facts
    intent: Optional[IntentResult]# Intent classification [NEW 2026-02-15]
    is_small_talk: bool           # True when CASUAL_SOCIAL >= 0.70 [NEW 2026-04]
    # ... plus emotional_context, uploaded_filenames, retrieval_query, user_name, query_analysis,
    #     last_exchange, metadata (read the dataclass for the full field list)

# Usage in orchestrator
context = await self.build_context(user_input, files, use_raw_mode)
# context.processed_query → for retrieval
# context.tone_instructions → for system prompt
# context.topics → for filtering

# Usage with prompt builder
prompt_ctx = await prompt_builder.build_prompt_from_context(context)
```

---

## Memory Operations

```python
# memory/memory_coordinator.py — Thin orchestrator
# All methods delegate to modular components. No inline logic.
# Init: parallel disk reads via ThreadPoolExecutor(3) for graph, profile, claims [CHANGED 2026-05-19]
class MemoryCoordinator:
    def __init__(self, ...):
        self._retriever = MemoryRetriever(...)    # Retrieval operations
        self._storage = MemoryStorage(...)        # Persistence operations
        self._shutdown = ShutdownProcessor(...)   # Session-end processing
        self.scorer = MemoryScorer(...)           # Scoring and ranking
        self.thread_manager = ThreadManager(...)  # Thread tracking
        self.claim_index = ClaimIndex(...)     # Staleness tracking [NEW 2026-03-25]
        self.fact_verifier = FactVerifier(...)  # Pre-storage conflict gate [NEW 2026-03-24]
        self.context_surfacer = ContextSurfacer(...)  # Proactive insights [NEW 2026-03-24]
        self.user_profile = UserProfile()      # Shared with orchestrator [CHANGED 2026-05-19]

    # Retrieval — delegates to MemoryRetriever
    async def get_memories(query, limit=20, topic_filter=None, min_gated=None) -> List[Dict]:
        return await self._retriever.get_memories(query, limit, topic_filter, min_gated)

    async def get_semantic_top_memories(query, limit=10) -> List[Dict]:
        return await self._retriever.get_semantic_top_memories(query, limit)

    # Storage — delegates to MemoryStorage
    async def store_interaction(query, response, tags=None, session_id=None, provenance=None,
                                user_text=None, ledger_receipt=None) -> Optional[str]:
        return await self._storage.store_interaction(...)  # same params, forwarded

    # Shutdown — delegates to ShutdownProcessor
    async def process_shutdown_memory(session_conversations=None):
        await self._shutdown.process_shutdown_memory(session_conversations)

    async def run_shutdown_reflection(session_conversations=None, session_summaries=None) -> bool:
        return await self._shutdown.run_shutdown_reflection(session_conversations, session_summaries)


# memory/memory_retriever.py — Retrieval pipeline
class MemoryRetriever:
    async def get_memories(query, limit=20, topic_filter=None, min_gated=None) -> List[Dict]:
        """
        1. Get recent from corpus (last N conversations)
        2. Query ChromaDB collections in parallel
        3. Combine recent + semantic results
        4. Apply multi-stage gating
        5. Rank with MemoryScorer
        6. Deduplicate by memory key
        7. Return top K

        Pool caps (2026-07-15): hybrid retriever per-collection n_results =
        min(limit*3, 200); gym/health semantic_count capped at 120. Junk guard:
        memory/utils.is_junk_conversation_doc drops API-error-sentinel turns +
        bare "test" exchanges at retrieval; is_junk_summary additionally rejects
        API-error sentinels [2026-08-03] + bracketed harness/truncation wrappers
        like "[Wafer: response was truncated...]" [2026-08-05] (purge stored docs:
        scripts/purge_error_memories.py — scans conversations, corpus, AND the
        summaries collection since 2026-08-03; dry-run first).

        Profile fact maintenance (2026-08-05): scripts/add_profile_fact.py asserts
        an owner-curated fact via THE deployed UserProfile.add_fact (dry-run
        default); scripts/purge_profile_facts.py deletes curated fact_ids from the
        profile (dry-run + pre-image backup; no other profile deletion API).

        Quick Profile fixes (2026-08-21): _update_quick_profile no longer gated
        on category==IDENTITY — the 08-05 timezone correction (categorized
        "preferences") never refreshed it, so junk timezone="your time" kept
        rendering every prompt (the in-function relation filter is the real
        test); school + program added to quick keys — durable identity facts
        belong in the always-rendered Quick Profile block, not the semantic
        fact lottery (tests/unit/test_profile_confirmation_recurrent.py).
        """

    async def get_semantic_top_memories(query, limit=10) -> List[Dict]:
        """Top memories with meta-conversational routing and gating."""

    async def get_facts(query, limit=8, sensitive_open=None) -> List[Dict]:
        """Semantic-primary fact ranking: 0.60*semantic + 0.20*confidence + 0.20*recency.
        Semantic floor: relevance < 0.30 caps recency weight at 0.05.
        Pulls limit*2 candidates for better selection."""

    async def get_skills(query, limit=5) -> List[Dict]:
        """Hybrid retrieval (1/3 recent + 2/3 semantic) from procedural_skills collection."""


# memory/memory_scorer.py — Scoring and ranking
class MemoryScorer:
    _intent_weight_overrides: Optional[Dict[str, float]] = None  # Set by PromptBuilder [NEW 2026-02-15]
    _graph_memory = None          # Set by PromptBuilder for graph-boosted scoring [NEW 2026-03]
    _entity_resolver = None       # Set by PromptBuilder for entity extraction [NEW 2026-03]

    def rank_memories(memories, current_query, current_topic=None, is_meta_conversational=False, weight_overrides=None) -> List[Dict]:
        """
        Score = weights['relevance']*rel + weights['recency']*recency + weights['truth']*truth
              + weights['importance']*importance + weights['continuity']*continuity
              + topic_match + structure + bonuses - penalties
        weight_overrides: per-intent SCORE_WEIGHTS override (from IntentClassifier)
        Falls back to _intent_weight_overrides if no explicit param.
        + staleness_penalty  # staleness_ratio * STALENESS_WEIGHT, 2x at 80%+, capped 0.4 [NEW 2026-03-25]

        Token overlap: _salient_tokens() and memory-side tokens are stemmed via _stem()
        (minimal suffix strip: -ment, -tion, -ing, etc.) to catch anxious/anxiety-type mismatches.
        Tag-keyword bonus: +0.15 max to continuity when query tokens match memory tags.
        Uses time_manager.current() instead of datetime.now() for testable time reference.

        Two-regime temporal decay [UPDATED 2026-05]:
        Small anchors (<=48h, "today"/"yesterday"): flat plateau inside window (~1.0),
        steep dropoff outside. Large anchors (>48h, "last week"/"last month"): peak near
        anchor, penalizes too-recent. Temporal anchor takes priority over time_manager
        and standard fallback.
        """

    def calculate_truth_score(query, response) -> float:
        """Base 0.5 + length/question/confirmation bonuses, capped at 1.0"""

    def calculate_importance_score(content) -> float:
        """Base 0.5 + length/question/keyword bonuses, capped at 1.0"""


# memory/shutdown_processor.py — Session-end processing [ENHANCED 2026-03]
class ShutdownProcessor:
    def __init__(self, corpus_manager, chroma_store, consolidator, fact_extractor, model_manager,
                 user_profile, storage, session_start, memory_coordinator=None,
                 thread_store=None, claim_index=None):
        """memory_coordinator enables pipeline-enriched proposal generation.
        claim_index enables staleness tracking on summary creation. [NEW 2026-03-25]"""

    async def process_shutdown_memory(session_conversations=None):
        """Parallelized pipeline [CHANGED 2026-05-19]:
        1) summaries: ShutdownProcessor.summarize_uncovered_blocks(cap) — blocks newer than the
           content-time watermark (memory/summary_coverage.py), at most SUMMARY_MAX_BLOCKS_PER_SHUTDOWN
           (default 1) per shutdown; source IDs via get_ids_by_timestamp_range,
        Phase A (parallel): session facts, LLM facts, behavioral patterns, procedural skills,
        Phase B (parallel): proposals, impl tracking, threads, wiki enrichment,
        Phase C (sequential): graph save, category cache, cross-dedup (dry_run only).
        After summary storage: extract claims → register in ClaimIndex → add staleness metadata
        NOTE: synthesis dreaming is NO LONGER in Phase B [CHANGED 2026-06-19] — it runs as a
        standalone step via run_synthesis_dreaming(), driven by main.py under its own
        SYNTHESIS_DREAM_TIMEOUT_S (240s) budget, outside the shared SHUTDOWN_TASK_TIMEOUT_S (60s).
        2026-08-22: _store_summary (raw add_to_collection('summaries',…) — bypasses
        chroma_store.add_summary, where the stream-artifact strip + is_junk_summary
        check live) now sanitizes + junk-rejects at entry; 2 summaries had landed with
        leading <|sep|>. scripts/strip_special_token_artifacts.py also scans/repairs
        the summaries collection + corpus content fields (dry run found exactly the 2)."""

    async def run_synthesis_dreaming():
        """Standalone shutdown step [NEW 2026-06-19]: candidate generation + filter.
        Generation is the PooledConceptSynthesisGenerator when SYNTHESIS_POOLED_ENABLED
        (the retired Tier 0/1/2 personal->wiki path only runs if pooled is off).
        Pulled out of process_shutdown_memory so its slow per-candidate LLM coherence judge
        isn't cancelled by the 60s reflection/fact budget. Self-gating (config/auto-halt). All generators are OFF in the shipped config
        (paused 2026-07-15; Settings toggle), so this step is a no-op unless the owner enables them."""

    async def _run_cross_collection_dedup():
        """Dry-run preview only: CROSS_DEDUP_AUTO_EXECUTE is False in every mode, so the shutdown pass
        logs findings but NEVER deletes (execution is a manual GUI action). Guarded to run once per process."""

    async def run_shutdown_reflection(session_conversations=None, session_summaries=None) -> bool:
        """LLM reflection generation + ChromaDB storage"""


# memory/cross_deduplicator.py — Cross-collection dedup [NEW 2026-02-13]
class CrossCollectionDeduplicator:
    def __init__(chroma_store, claim_index=None, entity_resolver=None):
        """Thresholds from CROSS_DEDUP_* config. Skips protected collections.
        After contradiction detection, cascades staleness via ClaimIndex. [NEW 2026-03-25]"""

    def run(dry_run=True) -> DedupPlan:
        """
        1. Load docs from target collections (facts, summaries, skills, proposals, reflections)
        2. Compute embeddings via chroma_store.embedding_fn
        3. Pairwise cosine → find duplicates >= 0.92 threshold
        4. Group facts by (subject, predicate) → find contradictions (different objects)
        5. Cluster exclusions [2026-08-03]: ephemeral predicates (current_feeling...),
           MULTI-VALUED relations (relation_classifier.MULTI_VALUED_RELATIONS —
           medication_name, goal, email_sent, likes...; plural values are legitimate,
           the live queue had medication_name=Zelphex scheduled for deletion because
           kavarin was newer), GENERIC catch-all predicates (is/has/thinks... — a
           71-entry `user | is` cluster of distinct emotional states), junk
           function-word subjects, and already-superseded facts (is_current=False)
        6. If not dry_run: DELETE duplicate copies; contradiction losers are
           SUPERSEDED (is_current=False + superseded_by=<keep_id>) — never deleted;
           retrieval already drops superseded facts and the mark is reversible.
           Collection access via store._get_collection() (raw `collections` dict =
           None placeholders pre-open — the refdocs silent-no-op bug class)
        Returns DedupPlan with full audit trail.
        """

    # Keep/delete priority (duplicate arm): summaries(5) > reflections(4) > skills(3) > proposals(2) > facts(1)
    # Protected (never scanned): conversations, obsidian_notes, reference_docs, wiki_knowledge
    # GUI: Status tab → "Preview Dedup" (dry_run) / "Run Dedup" (live)

# Config:
CROSS_DEDUP_ENABLED = True
CROSS_DEDUP_DUPLICATE_THRESHOLD = 0.92
CROSS_DEDUP_CONTRADICTION_THRESHOLD = 0.85
CROSS_DEDUP_ON_SHUTDOWN = True  # shutdown pass is dry_run=True only (CROSS_DEDUP_AUTO_EXECUTE = False in all modes)
CROSS_DEDUP_MAX_DOCS_PER_COLLECTION = 1000  # Per-collection cap

# Protected (never scanned): conversations, obsidian_notes, reference_docs, wiki_knowledge
```

---

## Escalation Tracker (Crisis Cooldown) **[NEW 2026-02-13]**

```python
# core/escalation_tracker.py
class ResponseStrategy(Enum):
    VALIDATE_AND_SUGGEST   # Default: validate + offer suggestions
    GROUNDING_PRESENCE     # Sustained escalation: drop advice, 2-3 sentences max
    QUIET_COMPANIONSHIP    # Sustained + ignored suggestions: 1-2 sentences, just be present
    GENTLE_REENGAGEMENT    # After de-escalation: carefully re-engage

class EscalationTracker:
    def __init__(self, escalation_threshold=3, deescalation_window=2, max_history=10,
                 distress_threshold=5, distress_grounding_max=3):
        """Tracks consecutive elevated/calm counts, suggestion engagement, tone velocity."""

    def update(self, tone_level, user_message, need_type=None, tone_trigger=None) -> ResponseStrategy:
        """Update with new message, return strategy. Tracks engagement with previous suggestions."""

    def record_response(response) -> None:
        """Extract suggestions from response for engagement detection on next turn."""

    def get_strategy_instructions() -> str:
        """Supplemental tone instructions appended to system prompt (or empty for default)."""

    def get_token_budget_override() -> Optional[int]:
        """QUIET=300, GROUNDING=500, GENTLE=800, default=None."""

    def get_escalation_velocity() -> float:
        """0.0 (stable) to 1.0 (rapid escalation) from last 5 tone values."""

    def get_debug_info() -> Dict:
        """Strategy, counts, velocity for debug logging."""

# Strategy transitions:
# VALIDATE → (threshold+ elevated) → GROUNDING → (2+ ignored) → QUIET
#   → (tone drops) → GENTLE → (sustained calm) → VALIDATE
# De-escalation nuance: need_type="PERSPECTIVE" = intensity shift → VALIDATE (not GENTLE)

# Integration in orchestrator:
# tracker.update(tone_level, user_message) → after build_context()
# tracker.get_strategy_instructions() → append to system prompt
# tracker.get_token_budget_override() → override tone-based budget
# tracker.record_response(response) → after generation

# GUI-path wiring [FIXED 2026-08-21]: the update site lived only on the unused
# process_user_query path — in production GUI use the tracker (and the safety
# canary) NEVER updated, so GROUNDING_PRESENCE/QUIET_COMPANIONSHIP never fired.
# orchestrator.build_full_prompt() now calls _update_safety_trackers(context)
# (tracker.update + safety_canary.observe) before building the system prompt
# (the old _build_prompt_phase site removed — would double-count), and
# gui/handlers._write_turn_telemetry() calls tracker.record_response(response)
# so ignored-suggestion detection works.
# Tests: tests/unit/test_escalation_gui_wiring.py (11)

# Config (app_config.py):
ESCALATION_ENABLED = True
ESCALATION_THRESHOLD = 3          # Consecutive ELEVATED/CRISIS before strategy shift
ESCALATION_DEESCALATION_WINDOW = 2  # Consecutive calm before gentle ends
ESCALATION_DISTRESS_THRESHOLD = 5  # Consecutive CONCERN-or-higher → grounding (slow-spiral guard)
```

## Anti-amplification / Valence Retrieval **[NEW 2026-07-21]**
```python
# utils/tone_detector.py — detect_crisis_level(msg, history, model_manager, previous_tone)
#   <8-word fast path exits early ONLY for recognizably-casual msgs; distress is
#   sticky across terse turns (previous_tone + heavy history); non-casual terse
#   reply mid-distress floored at CONCERN. Prevents short-turn spirals flatlining.
# core/escalation_tracker.py — consecutive_distress_count (CONCERN-inclusive) →
#   GROUNDING_PRESENCE at distress_threshold; GROUNDING/QUIET forbid excavating questions.
# memory/valence.py — negative_affect_score(text); cap_negative_memories(...)
# core/prompt/gatherer_memory.py::_apply_valence_cap — caps negative [RELEVANT MEMORIES]
#   fraction during distress (builder sets _distress_active from crisis_level).
VALENCE_RETRIEVAL_ENABLED = True
VALENCE_MAX_NEGATIVE_FRACTION = 0.5   # max negative memories per prompt in distress
VALENCE_NEGATIVE_THRESHOLD = 0.30
# Tests: tests/unit/test_anti_amplification.py

# Session-gap reset [2026-08-21]: _recent_distress_from_history applies the same
# TONE_STICKINESS_MAX_GAP_MINUTES boundary as previous_tone stickiness — a stale
# heavy turn from yesterday could re-latch the CONCERN floor after the gap-clear.
# Timestamp-less legacy rows still count as fresh (errs toward the safety floor).
# Tests: tests/unit/test_tone_stickiness_reset.py

# Distress-floor self-latch fix [2026-08-22]: the sticky floor's own CONCERN
# output fed _last_tone_level AND data/tone_state.json, chaining one latch
# indefinitely (LIGHT SUPPORT on every short technical message 10:41→14:36).
# tone_state.json now carries the TRIGGER — floor-produced levels never seed
# across restart (legacy trigger-less files still seed) — and the in-process
# floor chains at most TONE_FLOOR_CHAIN_MAX=3 consecutive turns (07-21
# anti-flatline preserved within budget); _recent_distress_from_history no
# longer slices [-window:] of a NEWEST-first list (was reading the OLDEST rows).
# conftest sandboxes _TONE_STATE_PATH + TURN_TELEMETRY_PATH per test (pytest
# runs had been writing PROD tone state + telemetry).
# Tests: tests/unit/test_tone_floor_self_latch.py (11)

# Borderline arbitration [FIXED 2026-07-25] — the Stage-4 borderline LLM
# fallback was dead since it shipped (generate_async returns a stream;
# .strip() crashed every call → borderline cases silently defaulted
# CONVERSATIONAL). Now generate_once under a timeout, plus a deterministic
# backstop: arbiter unavailable + top distress > conversational+0.08 +
# >= backstop floor → CONCERN (never higher).
TONE_LLM_FALLBACK_TIMEOUT_S = 4.0
TONE_BACKSTOP_MIN_SCORE = 0.37
# Tone-corroborated agentic veto: emotional_support @>=0.60 + tone >= CONCERN
# vetoes the agentic gate (gate.apply_intent_veto(..., tone_level=...)).
# Tests: tests/unit/test_tone_borderline_fallback.py

# Vent-shape narrowing [2026-08-15, extended 2026-08-21]: the tone vetoes and
# the no_search teacher require a first-person VENT — gate._is_vent_shaped now
# strips epistemic-stance markers ("I mean/I think/I'd say/idk/imo…") before the
# first-person test, so political/news commentary framed in first person is not
# a vent (7 no_search exemplars were wrongly taught on 08-18). New acute arm:
# MEDIUM/HIGH tone + non-info-seeking statement vetoes regardless of intent
# confidence; the emotional_support arm gained an info-seeking escape ("Look it
# up on Wikipedia" mid-distress still searches). no_search teaching requires
# elevated tone AND vent shape AND no proposed search_terms; mis-taught entries
# removable via scripts/purge_adaptive_exemplars.py --non-vent (scores stored
# entries against THE deployed _is_vent_shaped; dry-run first).
# web_search_trigger.is_personal_state_statement shares the epistemic stripping.
# Tests: tests/unit/test_tone_arbiter_hardening.py

# Tone-deferral clarify loop [NEW 2026-08-21]: a tone arm vetoing a REQUEST-shaped
# non-vent query (imperative without a lookup cue, e.g. "review the tuesday logs" —
# lookup-cue/interrogative shapes escape the veto instead) sets
# AgenticDecision.deferred_request + arms a one-shot module slot; handlers append a
# [DEFERRED REQUEST] system-prompt note (acknowledge + offer, never claim it ran);
# a terse affirmation on the next turn re-runs the ORIGINAL query veto-exempt.
# Vent-shaped turns never get the offer (anti-excavation); request-shaped queries
# never teach no_search. Tests: tests/unit/test_deferred_request_clarify.py (15)
```

---

## Intent Classifier **[NEW 2026-02-15]**

```python
# core/intent_classifier.py — Regex-first query intent classification (no LLM calls)
class IntentType(str, Enum):
    FACTUAL_RECALL       # "What's my dog's name?", "do you see X", "show me X"
    TEMPORAL_RECALL      # "What happened last week?"
    EMOTIONAL_SUPPORT    # "I feel so sad"
    CASUAL_SOCIAL        # "hey", "thanks", "bye"
    TECHNICAL_HELP       # "How do I fix this bug?"
    CREATIVE_EXPLORATION # "Let's brainstorm ideas"
    META_CONVERSATIONAL  # "What do you know about me?"
    PROJECT_WORK         # "Add a feature for notifications"
    GENERAL              # Fallback (no strong pattern match)

@dataclass
class IntentResult:
    intent: IntentType
    confidence: float              # 0.0 – 1.0
    source: str = "regex"          # "regex" | "stm_refined" | "semantic" [NEW 2026-08-03]
    weight_overrides: Dict[str, float]   # Override SCORE_WEIGHTS per intent
    retrieval_overrides: Dict[str, int]  # Override PROMPT_MAX_* per intent
    gate_threshold_override: Optional[float]  # Override gate threshold

    @property
    def intent_type(self):  # ALIAS for .intent [NEW 2026-07-03]
        """builder.py, agentic gate veto, and response planner read
        .intent_type. Before this alias they silently got None — wiki/web
        suppression and the agentic intent veto were DEAD in production.
        Keep the alias; regression-pinned in test_agentic_gate.py."""

class IntentClassifier:
    def classify(query: str, tone_level: str = None) -> IntentResult:
        """Regex patterns checked in order, highest confidence wins.
        Tone bias: HIGH/MEDIUM → EMOTIONAL_SUPPORT for ambiguous queries.
        TEMPORAL_RECALL: extracts temporal anchor via extract_temporal_window(),
        adds _temporal_anchor_hours to weight_overrides. [UPDATED 2026-02-17]"""

    def refine_with_stm(result: IntentResult, stm_intent: str = None) -> IntentResult:
        """Upgrade low-confidence results (< 0.50) using STM free-text intent.
        Keyword-matches STM text into IntentType. No extra LLM call.
        Refined confidence = INTENT_STM_REFINED_CONFIDENCE (0.60) — reaches
        the 0.60 routing floors, stays below the 0.75 agentic-veto floor.
        [UPDATED 2026-07-03; also added CASUAL_SOCIAL STM keywords]"""

# Per-intent profiles (_PROFILES dict) define:
#   weights: {relevance, recency, truth, ...} overrides for SCORE_WEIGHTS
#   retrieval: {max_mems, max_recent, max_summaries, ...} overrides for PROMPT_MAX_*
#   gate: threshold override for gate system
# Phase 8 added retrieval keys: max_reference_docs, max_narrative,
#   max_user_uploads, max_proactive, max_personal_notes
# Setting max_X=0 skips retrieval task entirely (no async call launched)

# Integration flow:
# ContextPipeline Stage 4.5 → classify() → IntentResult on ContextResult
# ContextPipeline Stage 6b  → refine_with_stm() after STM analysis
# PromptBuilder             → extracts retrieval_overrides + weight_overrides
# MemoryScorer              → uses weight_overrides in rank_memories()

# Semantic tier [NEW 2026-08-03]: when regex conf < 0.50, score the query
# against per-intent exemplar prototypes (INTENT_EXEMPLARS seeds + per-user
# learned exemplars from utils/adaptive_exemplars, domain "intent"; GENERAL has
# no prototype). Winner needs cos >= INTENT_SEMANTIC_MIN_SIM (0.45) + margin
# 0.05 → conf 0.60, source="semantic" (below the 0.75 veto floor). Teachers:
# regex hits >= 0.85 and STM refinements (refine_with_stm(query=...)); the
# tier never teaches itself, GENERAL never learned. Auto-labeling for the
# confusion matrix: scripts/auto_label_intents.py (LLM labels turn_records,
# --verify = dual-model agreement); scripts/label_intents.py = optional audit.
# Tests: tests/unit/test_intent_semantic_tier.py
# Elevated-tone teaching guard [2026-08-21]: _tone_is_elevated() (matches both
# tone encodings) — the confident-regex (>=0.85) and STM-refinement teachers
# never teach when tone is elevated (crisis vents were becoming learned
# temporal_recall prototypes on 08-18); refine_with_stm gained a tone_level
# param, threaded from context_pipeline. Classification/routing unchanged.
# Tests: tests/unit/test_intent_semantic_tier.py::TestElevatedToneNeverTeaches

# Config (app_config.py):
INTENT_ENABLED = True
INTENT_STM_REFINEMENT_THRESHOLD = 0.50
INTENT_STM_REFINED_CONFIDENCE = 0.60   # [NEW 2026-07-03]
PROMPT_SECTION_GATING_ENABLED = True  # Phase 8 eval-driven gating
INTENT_STYLE_INSTRUCTIONS_ENABLED = True  # [NEW 2026-07-03] per-intent style block
# Semantic tier envs [NEW 2026-08-03]:
#   INTENT_SEMANTIC_TIER (default on), INTENT_SEMANTIC_MIN_SIM=0.45,
#   INTENT_SEMANTIC_MIN_MARGIN=0.05, INTENT_EXEMPLAR_LEARNING (default on)
# Sibling adaptive-learning envs: TONE_EXEMPLAR_LEARNING, NEED_EXEMPLAR_LEARNING
#   (store: data/adaptive_exemplars.json via utils/adaptive_exemplars)
# encode_texts_cached(embedder, texts, cache, normalize=False) [2026-08-21]:
#   per-text embedding cache in utils/adaptive_exemplars — all four adopters
#   (tone, need, intent semantic tier, web-search anchors) re-encode only NEWLY
#   learned texts on a store-version bump instead of the whole seed+learned set;
#   each adopter owns its own cache dict (different embedding spaces never share)

# Intent → response style [NEW 2026-07-03]:
# core/tone_instructions.py:get_intent_style_instructions(intent, conf, crisis)
# injects a short per-intent style block into the system-prompt tail (after
# PROMPT_CACHE_BREAKPOINT). Requires conf >= 0.60 + CONVERSATIONAL tone;
# no block for emotional_support (tone owns it) or general.

# Turn telemetry [NEW 2026-07-03]:
# utils/turn_telemetry.py:record_turn() — one JSONL line per completed turn
# → logs/turn_records.jsonl: {ts, query, intent, intent_confidence,
#   intent_source, tone_level, is_small_talk, plan_points, plan_tone,
#   gate_triggered, gate_modes, gate_reason (incl. "intent-veto: X@0.NN"),
#   mode, uncertainty_*/review_* outcomes, response_len, model, session_id}
# Wiring: orchestrator._last_turn_signals + SubmitContext.telemetry →
# gui/handlers._write_turn_telemetry() at the storage-dispatch sites.
# Config: turn_telemetry section (enabled, path); env TURN_TELEMETRY_ENABLED.
```

---

## Gating System

```python
# processing/gate_system.py
class MultiStageGateSystem:
    async def filter_memories(self, query: str, memories: List[Dict], min_results: Optional[int] = None) -> List[Dict]:
        """
        Stage 1: candidate generation happens UPSTREAM — ChromaDB HNSW query
                 in the retriever (~50 candidates). No FAISS in the live memory path.
        Stage 2: batch cosine gate (batch_gate_memories):
                 - episodic bypass (metadata.type == "episodic" always passes)
                 - blended score: 85% cosine + 15% memory truth_score
                   (GATE_COSINE_WEIGHT env, default 0.85) + entity-match boost
                 - memories/summaries scored with the ChromaDB store's bge-small
                   embedder (injected via retrieval_embedder in main.py) against
                   GATE_REL_THRESHOLD_RETRIEVAL (0.60; deictic floor 0.61)
        Stage 3: optional cross-encoder rerank when many items survive
        """

    # min_results [2026-08-21]: batch_gate_memories/filter_memories accept
    # min_results — the GATE_MIN_MEMORIES (default 20) fail-soft floor is clamped to it
    # (the floor can only LOWER). Threaded from gatherer_memory.
    # _get_semantic_memories(min_gated=limit — the intent max_mems budget) →
    # memory_coordinator.get_memories(min_gated=) → memory_retriever → gate.
    # On 08-18 a bare "Hey" (casual_social max_mems=3) got 8 below-threshold
    # memories forced in and 21 rendered.
    # Tests: tests/unit/test_gate_min_results_cap.py

    # Forced-backfill QUALITY floor [2026-08-23]: forced items must still score
    # above threshold − GATE_FORCED_FLOOR_MARGIN (env, default 0.05) — fail-soft
    # means "don't starve an ordinary turn", not "force junk in"; 0 natural
    # passes now renders fewer-but-honest memories.
    # Tests: tests/unit/test_gate_forced_quality_floor.py

    async def filter_semantic_chunks(query, chunks) -> List[Dict]: ...
    async def filter_wiki_content(query, wiki_content) -> Tuple[bool, str]: ...
    # Wiki + semantic-chunk paths stay on the MiniLM gate embedder against the
    # legacy MiniLM-space threshold GATE_REL_THRESHOLD (0.18) — the two spaces'
    # thresholds are NOT interchangeable. Per-intent gate overrides mutate the
    # MiniLM cosine_threshold; the delta is translated into bge space via
    # effective_retrieval_threshold() (×~0.38 std ratio).

# Post-gate filter for personal notes (builder.py) [NEW 2026-03-20]
# After filter_memories(), notes below PERSONAL_NOTES_GATE_THRESHOLD (0.60; blended gate score, notes carry truth 0.9 → ≈cos 0.55)
# are dropped. General gate threshold is 0.18 (MiniLM space); personal notes need stricter filtering.
gated_notes = [n for n in gated_notes if n.get("relevance_score", 0) >= PERSONAL_NOTES_GATE_THRESHOLD]
```

---

## Prompt Building

```python
# core/prompt/builder.py — Thin orchestrator (delegates assembly to formatter.py, hygiene to hygiene.py,
# retrieval to gatherer_memory.py/gatherer_knowledge.py/gatherer_web.py via context_gatherer.py compositor)
class UnifiedPromptBuilder:
    async def build_prompt(user_input: str, config: Dict = None, search_query: str = None,
                           personality_config: Dict = None, system_prompt: str = None,
                           current_topic: str = None, fresh_facts: List = None,
                           memories: List = None, stm_summary: Dict = None,
                           crisis_level: str = None,
                           retrieval_overrides: Dict[str, int] = None,
                           weight_overrides: Dict[str, float] = None,
                           intent_type: str = None, intent_confidence: float = None, **kwargs) -> Dict[str, Any]:
        """
        Main entry. Gathers context from all sources in PARALLEL (asyncio.wait, 30s timeout, completed results kept, via
        ContextGatherer), applies hygiene (dedup/caps/backfill), gating, and token
        budget management (TokenManager, middle-out compression), then returns a
        structured context dict with sections: recent_conversations, memories, facts,
        fresh_facts, summaries, reflections, wiki, semantic_chunks, dreams,
        web_search_results (if triggered), graph_context, threads, ...
        Final string assembly is PromptFormatter._assemble_prompt().
        Token budget: PROMPT_TOKEN_BUDGET_DEFAULT=10000 (floor 8K, ceiling 16K;
        lowered from 15000 on 2026-07-15 via preregistered scripts/budget_experiment.py).
        2026-07-25: the default is now the OPERATIVE cap for API models — the
        model-aware fraction (ctx*0.12, ctx via MODEL_CONTEXT_LIMITS registry)
        can only lower the budget below it. Before this, prod silently ran
        15360 (the losing experiment arm) because the fraction capped only at
        the 16K ceiling and get_context_limit() hardcoded 128K for API models.
        reference_docs (self-docs) suppressed on distress/emotional_support
        turns (_should_suppress_reference_docs); near-empty Obsidian note
        chunks dropped (PERSONAL_NOTES_MIN_CHARS=60).
        Self-docs allow-gate cue extension (2026-08-21): _SELF_REFERENTIAL_CUE_RE
        gains "your updates/fixes/changes/changelog" + "fixes/updates/changes
        on|to|in you" — "check out your updates based on docs" classified general
        and never opened the allow-gate (TestSelfDocsAllowGate).
        retrieval_overrides / weight_overrides / intent_type come from IntentClassifier.
        Light-prompt path (2026-07-15): terse casual acks (QueryAnalysis.is_small_talk,
        set by query_checker.is_casual_acknowledgment; YAML light_prompt) short-circuit
        to _build_lightweight_context (recent 3 turns only) via _should_use_light_path —
        elevated tone always gets full context.
        2026-08-22: is_casual_acknowledgment disqualifies ack-PREFIXED imperatives
        via THE deployed gate._is_request_shaped ("Alright, check it out now" is a
        request, not an ack — the light path no longer swallows it).
        """

    async def build_prompt_from_context(self, context: ContextResult, memories=None, config=None) -> Dict[str, Any]:
        """Preferred entry from the orchestrator: reuses ContextPipeline results
        (tone, topics, intent, STM) instead of recomputing them."""
```

---

## Response Parsing

```python
# core/response_parser.py
class ResponseParser:
    """Pure static methods for parsing/cleaning LLM responses"""

    @staticmethod
    def parse_thinking_block(response: str) -> Tuple[str, str]:
        """Extract thinking content and final answer. Three layers:
        1. Tag-based: <thinking>/<think>/<reasoning>/<reason>/<output> extraction
           (reasoning tag family added 2026-07-03)
        2. Heuristic fallback: _detect_untagged_thinking() for models that dump
           reasoning without tags (meta-reasoning, instruction echoes, ≥2 pattern hits)
        3. Tag cleanup: strip_thinking_tag_leaks() for partial/malformed tags"""
        # Returns (thinking_content, final_answer)
        # If no thinking block: ("", full_response)

    @staticmethod
    def _detect_untagged_thinking(response: str) -> Tuple[str, str]:  # [NEW 2026-04-05]
        """Heuristic fallback: pattern-based detection of untagged chain-of-thought.
        Requires ≥2 distinct patterns, ≥20 char remaining answer."""

    @staticmethod
    def has_incomplete_thinking_block(response: str) -> bool:  # [NEW 2026-03-26]
        """True if opening <thinking>/<think> tag present but closing tag not yet.
        Used during streaming to suppress raw thinking text."""

    @staticmethod
    def extract_incomplete_thinking(response: str) -> str:  # [NEW 2026-03-26]
        """Extracts content after opening think tag when close not yet arrived."""

    @staticmethod
    def strip_reflection_blocks(response: str) -> str:
        """Remove <reflect>...</reflect> and [SYSTEM QUALITY REFLECTION]..."""

    @staticmethod
    def strip_xml_wrappers(text: str) -> str:
        """Remove <result>, <answer>, <final>, <output>, <response> wrappers"""  # [ENHANCED 2026-03-26]

    @staticmethod
    def strip_agentic_tool_tags(text: str) -> str:  # [NEW 2026-05-20]
        """Strip entire <tool>...</tool> blocks (search, memory, github, etc.) leaked into non-agentic responses."""

    @staticmethod
    def strip_prompt_artifacts(text: str) -> str:
        """Remove echoed prompt headers: [TIME CONTEXT], [FACTS], [RECENT CONVERSATION], etc."""

    @staticmethod
    def sanitize_for_storage(text: str) -> str:  # [NEW 2026-06-10]
        """Storage-grade strip of thinking-block leaks applied before persistence
        (every path funnels through memory_storage.store_interaction). Removes empty
        <thinking></thinking> pairs, a leading tagged thinking block, unclosed leading
        thinking (whole text is reasoning → returns ""), stray tag fragments, reflection
        blocks, and the kimi-3 trailing stream artifact [2026-08-03]. Skips the
        untagged-thinking heuristics (false-positive risk at the storage boundary).
        Prevents persisted leaks from re-teaching the model to emit literal thinking tags."""

    @staticmethod
    def is_empty_thinking_shell(text: str) -> bool:  # [NEW 2026-08-03]
        """True when text is ONLY thinking-tag markers (± whitespace) — the
        <thinking></thinking> shell between reasoning end and the first content
        token. Streaming keeps the 💭 indicator up instead of flashing the tags."""

    @staticmethod
    def strip_trailing_stream_artifact(text: str) -> str:  # [NEW 2026-08-03]
        """Remove the kimi-3 endpoint's stray trailing 'e' (lone content token
        before EOS: "…landed?e" / "…them.e"). Only strips a letter glued to
        terminal punctuation at end-of-text; "i.e"-abbreviations preserved.
        Wired into sanitize_for_storage() + both add_summary paths."""

    @staticmethod
    def strip_stream_special_tokens(text: str) -> str:  # [NEW 2026-08-21]
        """Remove edge runs of <|token|> special-token markers — kimi-3
        intermittently emits <|sep|> as the FIRST content chunk (11 stored
        corpus replies + 11 chroma docs since 08-18); mid-text mentions
        preserved. Folded into strip_trailing_stream_artifact so all 9
        display/storage call sites inherit. Historical repair:
        scripts/strip_special_token_artifacts.py (dry-run-first, daemon-guard,
        pre-image backup, applies THE deployed strip; --apply owner-gated)."""

    @staticmethod
    def strip_leading_empty_thinking_shell(text: str) -> str:  # [NEW 2026-08-22]
        """Strip a LEADING literal <thinking></thinking> shell once real content
        follows — kimi-3 emitted the tags as its first CONTENT chunks then the
        answer, so the shell-ONLY hold (is_empty_thinking_shell) never released
        and streaming showed the RAW buffer (~15s of literal tags until
        end-of-stream recovery; storage was clean). handlers strips the shell
        the moment content follows (sets thinking_complete); all four
        enhanced-path display yields also run strip_trailing_stream_artifact
        (edge <|sep|> no longer flashes mid-stream).
        Tests: tests/unit/test_stream_artifacts.py::TestEmptyShellThenContent."""
```

---

## LLM Generation

```python
# core/response_generator.py
class ResponseGenerator:
    async def generate_streaming_response(self, prompt: str, model_name: str, system_prompt: str = None,
                                          max_tokens: int = None, images: list = None) -> AsyncGenerator[str, None]:
        """Stream LLM response chunks.
        Detects reasoning/thinking content in streaming chunks and emits synthetic
        <thinking>/<\/thinking> wrapper tags for downstream handling."""  # [ENHANCED 2026-03-26]
        # First-token deadline [2026-10-27]: core/first_token_deadline.guard_first_chunk() waits for the
        # stream's first chunk under models.first_token_timeout_s (FIRST_TOKEN_TIMEOUT_S, shipped 30 s, <=0 off,
        # read live); on a stall it closes + re-opens the stream ONCE, a second stall raises FirstTokenTimeout
        # (turn fails like any stream error). Never retries after a chunk. Same guard on the agentic synthesis stream.

    async def _recover_reasoning_only(self, prompt, system_prompt, max_tokens, model_name=None):  # [NEW 2026-06]
        """Recovery retry when streaming returned reasoning but empty visible content
        (some reasoning models swallow the whole answer into the reasoning channel).
        Retries once non-streaming via generate_once(disable_reasoning=True), forcing
        the answer into normal content. Yields recovered text or nothing.
        Quality floor [2026-08-21]: _usable_reasoning_recovery — recovered text
        must be >=12 chars and sentence-shaped (terminal punctuation or newline),
        else discarded with a warning ('dy won't'-class garbage was stored as a
        response on 08-18); memory_storage never stores an empty assistant
        response either. Tests: tests/unit/test_reasoning_only_recovery.py"""

    # core/reasoning_stream_filter.py [NEW 2026-06]: filters INTERLEAVED reasoning/answer
    #   fragments within a streaming response — a reasoning model fusing a discarded draft
    #   onto the answer with no separator (an observed leak ran two clauses together with no
    #   space). Sits between the raw delta stream and the consumer so the fragment never reaches
    #   the user or storage. Complements _recover_reasoning_only above (whole-answer-swallowed
    #   -> retry; interleaved -> filtered inline).

    async def generate_best_of(self, prompt, model_name, system_prompt, question_text, context_hint="",
                               n=2, temps=(0.2, 0.7), max_tokens=512) -> str:
        """Generate N responses with temp variation, score and pick best"""

    async def generate_duel_and_judge(self, prompt, model_a, model_b, judge_model, system_prompt,
                                      question_text, context_hint="", max_tokens=512, temperature_a=None, ...) -> dict:
        """Two models compete, judge picks winner. Returns {'answer', 'winner', ...}"""

    async def generate_best_of_ensemble(self, prompt, generator_models, system_prompt, question_text,
                                        context_hint="", n_total=2, temps=(0.2, 0.7), max_tokens=512,
                                        selector_models=None, selector_max_tokens=64,
                                        weight_heuristic=0.5, weight_llm=0.5, judge_top_k=0, ...) -> ...:
        """Multiple generators + multiple judges with weighted scoring"""
```

---

## Best-of Handler [NEW]

```python
# core/best_of_handler.py
@dataclass
class BestOfResult:
    response: str        # Final answer
    used_best_of: bool   # True if best-of was used
    mode: str            # "duel", "ensemble", "single", "fallback"
    metadata: Dict       # Raw duel data, scores, etc.

class BestOfHandler:
    """Orchestrates best-of-N response generation modes"""

    def should_use_best_of(self, user_input: str, use_raw_mode: bool = False) -> bool:
        """Check if query qualifies (is question, meets token threshold)"""
        cfg = self._get_runtime_config()
        if not cfg["enable"] or use_raw_mode:
            return False
        qinfo = analyze_query(user_input)
        return qinfo.is_question and qinfo.token_count >= cfg["min_tokens"]

    async def generate(self, prompt, user_input, system_prompt, model_name, response_max_tokens=None) -> BestOfResult:
        """
        Mode selection:
        1. Duel: 2 generators + 1 judge (duel_mode=True, 2 generators)
        2. Ensemble: N generators + M judges (generators configured)
        3. Single: 1 model, N temps (fallback)

        Falls back to streaming on timeout (latency_budget_s).
        """
        cfg = self._get_runtime_config()
        if cfg["duel_mode"] and len(cfg["generator_models"]) == 2:
            return await self._generate_duel(...)
        elif cfg["generator_models"]:
            return await self._generate_ensemble(...)
        else:
            return await self._generate_single(...)

# Config (app_config.py; live values from config.yaml `features` section):
ENABLE_BEST_OF = False                              # shipped config.yaml enable_best_of: false (code default True)
BEST_OF_DUEL_MODE = False
BEST_OF_GENERATOR_MODELS = [...]   # shipped `features.best_of_generator_models` (list in config.yaml); duel needs exactly 2
BEST_OF_SELECTOR_MODELS = [...]    # shipped `features.best_of_selector_models` (judges); model names must resolve via models/model_manager.py
BEST_OF_LATENCY_BUDGET_S = 0.0                      # live yaml (app_config default 2.0)
```

---

## Storage Layers

```python
# memory/corpus_manager.py
class CorpusManager:
    def add_entry(query: str, response: str, tags=None, timestamp=None,
                  thread_id=None, thread_depth=None, thread_started=None,
                  thread_topic=None, is_heavy_topic=None, topic=None):
        """Append an interaction (+optional thread metadata) to the in-memory corpus."""

    def get_recent_memories(count: int = 3) -> List[Dict]:
        """Return last N episodic entries (timestamp-sorted)."""

    def get_recent_within_hours(hours: int = 24, max_count: int = 30) -> List[Dict]: ...

    def add_summary(content, tags=None, timestamp=None):  # [2026-08-21] accepts dict payloads too
        """Append a summary/reflection. Dict payloads are normalized
        (content/timestamp/created_at/type) — memory_storage.py passes a dict,
        and the old str-only path crashed so reflections never reached the
        in-memory corpus."""

    def save_corpus():
        """Atomic write: temp file → os.replace()"""


# memory/storage/multi_collection_chroma_store.py
class MultiCollectionChromaStore:
    # Collections (14 total): conversations, summaries, wiki_knowledge, facts, reflections, obsidian_notes, reference_docs, procedural, procedural_skills, proposals, threads, synthesis_results, visual_memories, daemon_self_notes

    def add_to_collection(name: str, text: str, metadata: Dict) -> str:
        """Embed text and store in the named ChromaDB collection. Returns doc_id."""

    def query_collection(collection_name: str, query_text: str, n_results: int = 5, query_embedding=None, where=None, **kwargs) -> List[Dict]:
        """Semantic search in one collection. Returns flat list of dicts with
        {id, content, metadata, relevance_score, collection, rank} (already un-nested)."""

    async def query_multiple_collections(collection_names, query_text, n_results=10, query_embedding=None) -> Dict[str, List[Dict]]:
        """Parallel multi-collection query; pre-embeds the query once."""

    def get_by_id(collection_name: str, doc_id: str) -> Optional[Dict]:  # [NEW 2026-03-26]
        """Direct document lookup by UUID → {id, content, metadata} or None"""

    # Per-request embedding cache [NEW 2026-05-18]
    def embed_query(text: str) -> list:
        """Pre-embed query text. Returns 384-dim vector for BGE-small."""
    def clear_embedding_cache() -> None:
        """Reset per-request cache. Call at start of each prompt build."""
    def _cached_embed(text: str) -> list:
        """Embed with cache — same text across parallel tasks shares one embedding."""
    # query_collection() auto-checks cache before re-embedding.
    # query_multiple_collections() pre-embeds once for all 4+ collection queries.
```

---

## Code Proposals System **[NEW 2026-02-05]**

```python
# memory/code_proposal.py — Pydantic data models + supervision fields
class CodeProposal(BaseModel):
    id: str                        # UUID
    title: str                     # Short title
    proposal_type: ProposalType    # feature|refactor|bugfix|test|docs|infra
    status: ProposalStatus         # PENDING|APPROVED|REJECTED|COMPLETED|FAILED
    source: ProposalSource         # GOAL_DIRECTED|SESSION_INSIGHT|USER_REQUEST|SHUTDOWN_ANALYSIS|AGENT_BRANCH
    priority: int                  # 1-10 (LLM-assigned)
    reasoning: str                 # Why this change is needed
    description: str               # Detailed description
    implementation_steps: List[ImplementationStep]  # Ordered steps
    affected_files: List[str]      # File paths
    tags: List[str]                # Keywords
    estimated_complexity: str      # low|medium|high
    # Supervision fields (branch gating)
    risk_level: RiskLevel          # low|medium|high|critical
    touches_core_system: bool      # Modifies orchestrator/pipeline/coordinator/safety?
    depends_on: List[str]          # Proposal IDs that must complete first
    test_files: List[str]          # Actual test file paths
    outcome: Optional[ProposalOutcome]  # Review record (accepted, notes, merged_at, reviewed_by)

    def to_metadata(self) -> dict:     # Flat dict for ChromaDB
    @classmethod from_metadata(cls, metadata) -> CodeProposal:  # Reconstruct from ChromaDB (backward-compat)
    def record_outcome(accepted, notes, merge_branch, reviewed_by):  # Human review outcome

# config/feature_registry.py — Retrospective shipped-feature catalog
load_registry(force=False) -> List[FeatureEntry]  # Cached YAML loader
get_feature(proposal_id) -> FeatureEntry        # Single lookup
get_dependencies(proposal_id) -> List[str]      # Transitive BFS
get_core_features() -> List[FeatureEntry]       # touches_core_system=True
check_conflicts(proposed_files) -> List[FeatureEntry]    # File overlap detection


# knowledge/proposal_generator.py — LLM-based proposal generation
class GoalDirectedGenerator:
    def __init__(self, model_manager=None, repo_path=".", model_alias="claude-opus-4.8", max_proposals=5):
        pass

    async def generate_proposals(extra_context="", max_proposals=None) -> List[CodeProposal]:
        """
        1. Read CLAUDE.md, QUICK_REFERENCE.md, PROJECT_SKELETON.md (filtered), GOALS.md, git log
        2. Build creative prompt with full project context
        3. Call LLM for structured JSON
        4. Parse + validate into CodeProposal objects
        """

    async def generate_proposals_with_context(pipeline_context, extra_context="", max_proposals=None) -> List[CodeProposal]:
        """Same as above but with pre-gathered rich context from Daemon retrieval pipeline."""

    async def generate_code_for_proposal(proposal, output_dir=None) -> Dict:
        """
        Generate actual implementation code for every step.
        1. For each step: read source (modify), build prompt, call LLM
        2. Write files to staging: data/proposal_code/<proposal_id>/
        3. Create _manifest.json
        Returns: {proposal_id, output_dir, files: {path: content}, errors: [...]}
        """


# memory/proposal_store.py — ChromaDB-backed storage
class ProposalStore:
    def __init__(self, chroma_store=None):
        pass

    def store_proposal(self, proposal: CodeProposal) -> Optional[str]:
        """Embed title+reasoning, store in 'proposals' collection. Returns doc_id."""

    def query_proposals(self, query: str, n_results: int = 10, status_filter: Optional[List[str]] = None) -> List[CodeProposal]:
        """Semantic search with an optional status filter."""

    def check_similarity(self, proposal, threshold: Optional[float] = None) -> Optional[str]:
        """ID of a similar existing proposal, else None (cosine OR title word overlap >= 0.60 Jaccard;
        threshold defaults to CODE_PROPOSALS_DEDUP_THRESHOLD)."""

    def get_for_dedup(self, limit: int = 25) -> str:
        """Get recent proposal titles for dedup context in generator prompt."""


# core/prompt/proposal_filter.py — Prompt-injection retrieval/ranking pipeline [NEW 2026-02-09]
class ProposalFilter:
    def __init__(chroma_store=None, gate_system=None, model_manager=None):
        pass

    async def get_proposals(query, limit=3) -> List[Dict]:
        """
        Full pipeline: project-relevance check → ProposalStore query (utility query)
        → keyword dedup → semantic dedup → gate scoring → composite scoring
        → novelty penalty → diversity selection → optional LLM pairwise ranking.
        Returns [{content, metadata, relevance_score}, ...] ready for prompt.
        """

    # Composite score = w_priority(0.30) * priority + w_breadth(0.20) * breadth
    #                 + w_recency(0.10) * recency + w_goal(0.40) * goal_alignment
    # (live pipeline passes CODE_PROPOSALS_WEIGHT_* config constants; the method's
    #  signature defaults 0.20/0.30 for recency/goal are dead)
    # Novelty penalty: multiplicative factor from git commit overlap (0.5-1.0)
    # Diversity: overlap-coefficient anti-clustering (threshold 0.34)


# memory/shutdown_processor.py — Pipeline-enriched proposal generation [ENHANCED 2026-02-09]
class ShutdownProcessor:
    def __init__(..., memory_coordinator=None):
        """memory_coordinator enables pipeline-enriched proposal generation."""

    async def _generate_proposals(session_conversations):
        """Routes through pipeline-enriched path (rich context from MemoryCoordinator)
        or falls back to _generate_proposals_cold() (truncated excerpts + file reads only)."""

    async def _generate_proposals_cold(sess_items, generator, dedup_context):
        """Original fallback: conversation excerpts + file reads only."""

    async def _gather_proposal_context(sess_items) -> str:
        """Parallel retrieval: memories, skills, facts, reflections, summaries,
        git commits, user profile. Builds structured context sections."""


# Config (app_config.py; config.yaml `code_proposals:`). OFF in the shipped config (`enabled: false`, Settings
# toggle) and forced off in DAEMON_MODE=user (the shipped mode), which also forces CODE_PROPOSALS_PROMPT_ENABLED off:
CODE_PROPOSALS_ENABLED = False
CODE_PROPOSALS_MAX_PER_SESSION = 5
CODE_PROPOSALS_DEDUP_THRESHOLD = 0.70
# Proposal generation context: CLAUDE.md, QUICK_REFERENCE.md (full),
# PROJECT_SKELETON.md (filtered, excludes Core Components section),
# GOALS.md, git log (last 10 commits). All read live from disk.
# Prompt integration (code default True; off in user mode):
CODE_PROPOSALS_PROMPT_ENABLED = True
CODE_PROPOSALS_PROMPT_MAX = 3
CODE_PROPOSALS_KEYWORD_DEDUP_TAG_THRESHOLD = 0.60
CODE_PROPOSALS_SEMANTIC_DEDUP_THRESHOLD = 0.75
CODE_PROPOSALS_LLM_RANKING = False             # Tournament-bracket pairwise ranking
CODE_PROPOSALS_LLM_RANKING_MODEL = "gpt-4o-mini"
CODE_PROPOSALS_WEIGHT_PRIORITY = 0.30
CODE_PROPOSALS_WEIGHT_BREADTH = 0.20
CODE_PROPOSALS_WEIGHT_RECENCY = 0.10
CODE_PROPOSALS_WEIGHT_GOAL_ALIGNMENT = 0.40
```

---

## File Upload System **[ENHANCED 2026-02-10]**

```python
# utils/file_processor.py — Processes text documents and images
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.gif', '.webp'}

@dataclass
class ProcessedFile:
    filename: str; extension: str; content_text: str; file_path: str
    is_image: bool; media_type: str; base64_data: str; file_size: int; error: str

@dataclass
class ProcessedFilesResult:
    text_content: str               # Backward-compatible merged text
    processed_files: List[ProcessedFile]  # All files
    images: List[ProcessedFile]     # Image files only (base64 encoded)
    documents: List[ProcessedFile]  # Text documents only

class FileProcessor:
    async def process_files(user_text, files) -> str:
        """Legacy API — delegates to process_files_structured(), returns .text_content"""

    async def process_files_structured(user_text, files) -> ProcessedFilesResult:
        """New API — returns structured result with separate image/document handling.
        Images: base64 encoded, saved to data/uploads/<timestamp>_<filename>
        Documents: text extracted, security validated (path traversal, size limits, CSV sanitization)
        PDF: pdfplumber with table extraction — tables rendered as markdown pipe tables
        DOCX: python-docx with table extraction — tables rendered as markdown pipe tables
        XLSX: openpyxl — each sheet rendered as a markdown table with heading
        JSON/YAML/HTML/XML: read as plain text, wrapped in code fences
        MD/TXT/LOG: read as plain text
        """

# gui/handlers.py — Upload persistence (fire-and-forget background task)
async def _persist_uploads(orchestrator, files_result):
    """Store uploads to ChromaDB reference_docs with type='user_upload' metadata.
    Images also store is_image, media_type, image_path metadata.
    Upload images injected into note_images for multimodal model use."""

# core/prompt/gatherer_knowledge.py — Retrieval (KnowledgeRetrievalMixin)
async def get_user_uploads(query, limit=5) -> List[Dict]:
    """Fetch from reference_docs, filter to type='user_upload' only.
    Staleness gate (2026-08-05): _upload_is_live keeps an upload only if fresh
    (<= USER_UPLOADS_MAX_AGE_DAYS=3) or relevance >= USER_UPLOADS_MIN_RELEVANCE=0.62
    (recalibrated 0.5->0.62 2026-08-14: rel=1/(1+2(1-cos)) in bge space; 0.5 ~ cos 0.5 = any-text)."""
async def get_reference_docs(query, limit) -> List[Dict]:
    """Fetch from reference_docs, filter OUT type='user_upload'."""

# Config (app_config.py):
FILE_UPLOAD_ALLOWED_EXTENSIONS = [...]  # defined in config/app_config.py: text/code/office/PDF/image types (also .srt, .vtt, .zip, .r, .rmd, .odt, .xls) — read the constant for the full list
FILE_UPLOAD_IMAGE_DIR = "data/uploads"
PROMPT_MAX_USER_UPLOADS = 5
```

---

## Agent Session Safety

```python
# utils/fs_snapshot.py — Filesystem manifest for agent session snapshots
sha256_file(path: str | Path) -> str
should_exclude(rel: str) -> bool
iter_snapshot_files(root: str | Path) -> list[Path]
create_manifest(root: str | Path) -> dict[str, dict]   # {rel_posix: {size, mtime, sha256}}
save_manifest(manifest, path) -> None
load_manifest(path) -> dict
diff_manifests(before, after) -> dict                   # {added: [], deleted: [], modified: []}
# CLI: python -m utils.fs_snapshot create ROOT OUTPUT
# CLI: python -m utils.fs_snapshot diff BEFORE AFTER

# utils/destructive_op_guard.py — Git command classifier
classify_git_args(args: list[str]) -> dict              # {subcmd, destructive: bool, reason}
is_destructive_git_args(args: list[str]) -> bool
unlock_allowed(env=None, root=None) -> bool             # Checks ALLOW_DESTRUCTIVE_OPS=1 or .agent_allow_destructive_once

# utils/shell_cmd_guard.py — Shell command classifier (rm, mv, rmdir, chmod, truncate, find)
classify_shell_cmd(args: list[str], repo_root=None) -> dict  # {command, destructive, severity, reason, targets}
is_destructive_shell_cmd(args: list[str], repo_root=None) -> bool
# PROTECTED_DIRS / PROTECTED_FILES: frozensets in utils/shell_cmd_guard.py (.git, data/, config/, memory/, core/, main.py, daemon.spec, ...)
# ALWAYS_BLOCKED_TARGETS: ., .., /, ~, * — cannot be unlocked
# Classifiers for: rm, mv, rmdir, chmod, truncate, find

# utils/python_fs_guard.py — Python filesystem monkey-patch guard (10 patched functions)
activate(repo_root=None)     # Monkey-patches os.remove, os.unlink, os.rmdir, os.rename,
                             #   os.replace, shutil.rmtree, shutil.move,
                             #   shutil.copyfile, shutil.copy, shutil.copy2
deactivate()                 # Restore original stdlib functions
agent_mode()                 # Context manager (ContextVar tokens), sets agent mode for checks
is_active() -> bool
set_agent_mode(active: bool)
# Only blocks in agent mode (Daemon's own runtime is unguarded)
# Checks both source AND destination for rename/replace/move
# Copy functions check DESTINATION only (reading source is safe)
# Always-blocked targets cannot be unlocked
# scripts/bin/usercustomize.py auto-activates guard in child Python interpreters

# utils/daemon_guard.py — Live-Daemon detection for store-writing scripts [NEW 2026-08-21]
daemon_running(repo_root=None) -> bool   # Resolves each main.py candidate's /proc/<pid>/cwd
                                         #   against the repo root — a relative-path launch
                                         #   (python main.py inside the repo) can't hide it
# Replaces the per-script pgrep-cmdline "Daemon_v1" grep (defeated 2026-08-21 by a
# relative-path launch; an --apply ran against a live store). All 8 store-writing
# scripts delegate; old heuristic kept as import-failure fallback.
# Tests: tests/unit/test_daemon_guard.py
#   (when scripts/bin/ on PYTHONPATH; skipped during pytest/coverage; disable with DISABLE_FS_GUARD=1)

# Shell scripts:
# scripts/agent_session_start.sh  — Pre-agent snapshot (git state + manifest + untracked tarball)
# scripts/agent_session_audit.sh  — Post-agent audit (manifest diff, git status comparison)
# scripts/safe_git.sh             — Safe git wrapper (blocks restore/reset --hard/clean/push)
# scripts/safe_cmd.sh             — Shell wrapper for destructive commands (mirrors safe_git.sh unlock pattern)
# scripts/activate_guards.sh      — Source to prepend scripts/bin/ to PATH; wraps rm, mv, rmdir,
#                                    chmod, truncate, find through safe_cmd.sh transparently
# scripts/bin/                    — PATH wrapper scripts (rm, mv, rmdir, chmod, truncate, find)
#                                    that route through safe_cmd.sh
```

---

## Helper Utilities

```python
# utils/topic_manager.py
class TopicManager:
    def update_from_user_input(text: str) -> None: ...   # track topic state per turn
    def get_primary_topic(text: str = None) -> Optional[str]:
        """spaCy NER extraction (_spacy_ner_extraction / best noun chunk),
        LLM fallback (_llm_fallback) when ambiguous/empty."""
    def resolve_topic(text: str = None) -> Optional[str]: ...


# utils/time_manager.py
def format_relative_timestamp(ts: datetime, now: datetime = None) -> str: ...
    # [2026-10-25, BC-103] sub-day ages beside the stamp: "(today, 1 min ago)", "(today, 1 h 20 min ago)",
    # "(yesterday, 16 h ago)", "(tomorrow, in 9 h)", "(today, in 30 min)"; older = day labels. Aware datetimes -> to_naive_local.
def render_timestamp_label(ts, now: datetime = None) -> str: ...  # any stored shape (datetime / ISO str); never raises
class TimeManager:
    def calculate_active_day_decay(timestamp, decay_rate: float = 0.05) -> float:
        """Decay over ACTIVE days (days the user actually talked), not wall-clock."""
    def current() -> datetime: ...        # testable time reference (used by scorer)
    def time_since_previous_message() -> str: ...  # "N/A" on first message of session


# models/tokenizer_manager.py
class TokenizerManager:
    def count_tokens(text: str, model_name: str = None) -> int:
        """Count tokens; tiktoken for API models, HF tokenizer for local models."""
    def get_tokenizer(model_name: str): ...
```

---

## Consolidation & Facts

```python
# memory/memory_consolidator.py [REFACTOR 2026-05-31: single extractive path]
EXTRACTIVE_SUMMARY_PROMPT   # one copy of the extractive-bullets prompt (was duplicated)
class ConsolidatedSummary(BaseModel):  # content, timestamp, tags, importance_score
    ...
class MemoryConsolidator:
    async def consolidate_memories(self, memories: List[Dict[str, Any]]) -> Optional[ConsolidatedSummary]:
        """Single entry point for BOTH mid-session ({'query','response'}) and shutdown
        ({'content','q','a'}) shapes. Normalizes via _entries_to_excerpts(), then:
        <=2 slices -> pass through extractively (NO LLM); larger -> EXTRACTIVE_SUMMARY_PROMPT.
        Returns None when there is nothing to summarize (empty material / no model_manager)."""
    # shutdown_processor._consolidate_block() now delegates here (one prompt, one place).


# memory/fact_extractor.py [ENHANCED 2026-03: entity facts, 2026-05: ephemeral filtering]
class FactExtractor:
    async def extract_facts(query, response, conversation_context=None, observed_at=None) -> List[MemoryNode]:
        """
        Multi-stage extraction with dual-budget system:
        1. Correction detection (0.9+ confidence): "I'm X, not Y", "actually X"
        2. spaCy dependency parsing for SRO triples
        3. REBEL neural extraction (if enabled)
        4. Regex fallback patterns

        Dual budget [NEW 2026-03]:
        - User facts (subject="user"): capped at USER_FACTS_PER_TURN_CAP (6)
        - Entity facts (subject=entity name): capped at ENTITY_FACTS_PER_TURN_CAP (4)
        - Entity facts require ENTITY_FACT_MIN_CONFIDENCE (0.55)
        - Entity metadata: fact_scope, entity_type (spaCy NER), user_connection

        Ephemeral filtering [NEW 2026-05]:
        - Blocks ephemeral predicates (from PROFILE_EPHEMERAL_RELATIONS config)
        - Blocks boolean-only values ("true"/"false"/"yes"/"no")

        Personal vocab [NEW 2026-06]: preference slots, entity casing, and
        generic subjects are merged at import from the user_profile.personal_vocabulary
        config block (PROFILE_PERSONAL_* constants) — source ships generic.
        """

# memory/llm_fact_extractor.py [ENHANCED 2026-05: ephemeral filtering]
# _is_ephemeral_relation(rel) — checks against PROFILE_EPHEMERAL_RELATIONS config
# _is_boolean_noise(obj) — rejects facts where object is just true/false/yes/no
# _normalize_triple() blocks both ephemeral predicates and boolean noise before storage
# LLM prompt updated to discourage transient state extraction

# memory/memory_retriever.py [ENHANCED 2026-06: supersession + per-relation TTL]
# get_facts() now: (1) drops facts marked is_current=False / superseded_by (explicit
#   supersession, set by fact verification or scripts/cleanup_stale_illness.py), then
#   (2) ages out transient facts past their per-relation TTL via relation_classifier:
#   health-transient (illness/recovery/symptom) → PROFILE_HEALTH_TRANSIENT_TTL_HOURS (~96h),
#   standard ephemeral (mood/activity) → PROFILE_EPHEMERAL_TTL_HOURS (~24h), durable → never.
#   CrossEncoder rerank predict() now offloaded via asyncio.to_thread (non-blocking).

# memory/relation_classifier.py [NEW 2026-06] — SINGLE source of truth for relation→TTL
# ephemeral_ttl_hours(relation) -> Optional[float]; is_ephemeral_relation(relation) -> bool
#   Used by user_profile.get_category() (profile TTL) AND memory_retriever (facts TTL) — ends an
#   earlier 3-way drift. _DURABLE_OVERRIDES pins disability/chronic_condition/diagnosis durable.
#   [2026-08-03] Also hosts MULTI_VALUED_RELATIONS + GENERIC_PREDICATES +
#   is_multi_valued_relation() — cross-dedup contradiction-cluster exclusions
#   (plural values are not conflicts; is/has relation names carry no claim identity).

# Helper functions [NEW 2026-03]:
def _detect_entity_type(subject, nlp) -> str:
    """spaCy NER → PERSON, ORG, GPE, PRODUCT, WORK_OF_ART, or UNKNOWN"""

def _detect_user_connection(subject, source_text) -> Optional[str]:
    """Regex: 'my X', 'X is my', 'X, my' → "user's boss" etc."""
```

---

## Knowledge Graph [NEW 2026-03]

```python
# memory/graph_models.py — Pydantic data models
class GraphNode(BaseModel):
    entity_id: str; display_name: str; entity_type: str = ""; metadata: Dict = {}
class GraphEdge(BaseModel):
    source_id: str; target_id: str; relation: str; weight: float = 1.0
    def to_natural_language(self, source_display="", target_display="", with_attribution=False) -> str:  # "<user> has brother <name>" (stance-aware since 2026-08-23)

# memory/graph_memory.py — NetworkX DiGraph wrapper
class GraphMemory:
    add_entity(node: GraphNode) -> str   # Upsert (merges metadata)
    add_relation(edge: GraphEdge, fact_id="")  # Add or strengthen weight (there is no add_edge)
    get_entity(entity_id) -> Optional[GraphNode]
    get_relations(entity_id, direction="both") -> list[GraphEdge]
    neighbors(entity_id, depth=1, *, hub_barrier=False, hub_degree=None, skip_relations=frozenset()) -> Dict[str, List[GraphEdge]]  # BFS
    subgraph_around(entity_id, depth=2) / shortest_path(source, target) / remove_entity(entity_id)
    resolve_entity(mention) / register_alias(alias, entity_id)
    save(*, raise_on_error=False) / load()   # JSON at data/knowledge_graph.json

# memory/entity_resolver.py — Alias resolution
class EntityResolver:
    resolve(mention) -> Optional[str]     # Alias → canonical entity_id (delegates to GraphMemory.resolve_entity)
    resolve_or_create(mention, entity_type="other", ...) -> str
    learn_alias(alias, entity_id, context="")
    save_external_aliases()               # JSON at data/entity_aliases.json

# utils/safe_json.py — Persistence safety for critical JSON stores [NEW 2026-07-14]
# Used by: graph, entity aliases, user profile, corpus, claim index
def atomic_write_json(path, data):        # temp + fsync + os.replace (crash can't truncate)
def load_critical_json(path, label):      # missing → None (fresh); 0-byte → fresh + warning;
                                          # corrupt → quarantine copy (<path>.corrupt-<ts>) +
                                          # raise CorruptStoreError (NEVER silent empty reset —
                                          # that would overwrite user data on next save).
                                          # main.py catches CorruptStoreError → actionable
                                          # message + exit(1); memory_coordinator re-raises it
                                          # through its broad init excepts.

# utils/preflight.py — Startup preflight for gui/cli modes [NEW 2026-07-14]
def run_preflight() -> PreflightResult:   # fatal: data dir unwritable (aborts startup)
                                          # warnings: OPENAI_API_KEY missing/placeholder,
                                          # TAVILY_API_KEY missing, spaCy model missing
                                          # (all warn + continue: graceful degradation)

# utils/backup_manager.py — Automated memory-store backups [NEW 2026-07-14]
# Shutdown phase 5/5 (main._do_shutdown_async) + scripts/restore_backup.py --backup-now
def run_backup(reason, include_chroma=None) -> BackupResult:
    # <backup.dir>/<ts>/ = JSON stores (every run) + chroma tree (only when the
    # newest chroma backup is older than backup.min_interval_hours; sqlite files
    # copied via the sqlite3 backup API). Retention: newest N + newest chroma
    # backup; prune only touches dirs containing our manifest.json.
    # JSON stores come from utils/backup_manager.py's candidate list (graph + aliases, user profile, corpus, claim index,
    # surfacing history, adaptive exemplars, learned relations, tone_state, pending_actions, curation_queue, claim ledger,
    # data/day_count_anchors.json [2026-10-27], narrative_stale flag); absent files are skipped (existing_only).
# Restore: scripts/restore_backup.py --restore <name> [--apply]  (dry-run default,
#   refuses while Daemon runs, moves current data to *.pre-restore-<ts>, never deletes)
# Export: scripts/export_user_data.py [--no-chroma]  → portable tar.gz + import README

# utils/log_rotation.py — Startup log-growth bounding [NEW 2026-07-14]
def run_startup_log_maintenance():        # turn_records.jsonl / daily_notes.log:
                                          #   numbered rotation over size cap
                                          # actions_audit.jsonl: timestamped archive
                                          #   (audit history never deleted)
                                          # daemon_debug_<ts>.log archives: gzip >7d,
                                          #   delete >90d (live log untouched)
                                          # YAML section log_maintenance

# Store schema versions [NEW 2026-07-14]: knowledge_graph.json + claim_index.json
# carry schema_version (missing=1). check_schema_version() refuses newer-than-
# supported files (StoreVersionError → same startup-abort path as corruption).

# memory/graph_utils.py — Shared helpers for scoring + expansion
def extract_graph_entities(text, resolver, graph_memory=None) -> Set[str]:
    """Trigram→bigram→single word alias resolution, strips punctuation, skips stopwords."""
def get_related_display_names(entity_ids, graph_memory, depth=1, skip_ids=None) -> Set[str]:
    """BFS neighbor display names."""
def get_related_entity_ids(entity_ids, graph_memory, depth=1) -> Set[str]:
    """BFS neighbor entity IDs."""
def _is_expansion_junk(name) -> bool:  # [NEW 2026-03-15]
    """Rejects empty/≤2 chars, 4+ words, digit-starting, temporal, measurement, verb phrases."""
def rank_expansion_candidates(entity_ids, graph_memory, depth=2, skip_ids=None, max_terms=8, hub_degree=None, min_mentions=None) -> List[str]:  # [NEW 2026-03-15; hub-aware BFS + read-time TTL 2026-06]
    """Ranks by non-hub edge count (lateral connectivity), filters junk, returns ordered names.
    Hub-aware BFS: a hub node (in skip_ids, or degree >= GRAPH_EXPANSION_HUB_DEGREE, default 30)
    may be REACHED but is never expanded THROUGH — an incidental token linking to the "user" star
    hub can't dump the whole personal neighbourhood (pets/project terms) into
    unrelated queries; only seed entities fan out. Honours read-time TTL: stale transient edges
    (past their per-relation horizon, via GraphMemory._edge_is_stale_transient -> relation_classifier)
    are dropped from traversal + scoring (no deletion; a fresh mention refreshes last_seen).
    Stance [2026-08-23]: edges with EXPLICIT appraisal/inferred stance metadata are excluded.
    Min-mentions evidence bar [2026-08-23]: candidates with mention_count below
    GRAPH_EXPANSION_MIN_MENTIONS (default 2; env var read in memory/graph_utils.py, 0 disables) are skipped —
    single-mention nodes never become expansion terms (nodes without the field pass)."""

# Ingestion (memory_storage.py:_ingest_fact_to_graph):
# Called after each add_fact(). _is_graph_worthy_object() rejects:
#   4+ word phrases, generics, temporal ("2 years"), measurements ("20lbs"),
#   verb phrases ("stopped being religious"). Rejected → stored as subject-node metadata.
# Duplicate edges strengthen weight (DiGraph, not MultiDiGraph).

# Retrieval (gatherer_knowledge.py / gatherer_memory.py):
# get_graph_context() → BFS from query entities, returns natural language sentences (gatherer_knowledge.py)
# _expand_query_with_graph() → calls rank_expansion_candidates() (connectivity-ranked, junk-filtered) (gatherer_memory.py)

# Scoring (memory_scorer.py):
# graph_bonus = min(0.05 * graph_entity_matches, GRAPH_SCORING_BOOST_CAP)
# Graph refs (_graph_memory, _entity_resolver) set/cleared by builder.py around gather

# Scripts:
# scripts/migrate_facts_to_graph.py --dry-run  # Populate graph from existing facts
# scripts/cleanup_graph_junk.py --execute       # Remove junk nodes, migrate to metadata
# scripts/graph_junk_cleanup.py                 # Manual junk cleanup; dry-run-first, --apply removes
#   only reviewed/uncommented ids after a JSON backup (GraphMemory.remove_entity()). [NEW 2026-06]
# scripts/graph_relation_normalize.py           # Re-canonicalize edge relations through the deployed
#   normalize_relation(); merges (src,canon,tgt) collisions. Dry-run-first, --apply backs up. [NEW 2026-07-14]

# Wikidata typed-edge enrichment [NEW 2026-07-14] (knowledge/wikidata_enrichment.py):
# Shutdown Phase B step: personal entities exact-matching the offline cache
# (data/wikidata_cache.json) gain whitelisted typed edges (instance_of, part_of, ...).
# Anchored (never mass import), 1-hop, capped (5/entity, 50/run, 25 new nodes/run);
# taxonomic relations forward-only (reverse instance_of = category-member junk fan-in).
# Idempotent via wikidata_qid metadata stamp. Config: wikidata_enrichment YAML section.
```

---

## Stance / Epistemic Tagging **[NEW 2026-08-23]**

```python
# memory/stance_classifier.py — single-source deterministic stance core
# Stances: objective / appraisal / reported / inferred / unknown
# LEGACY_STANCE_DEFAULT = "unknown" (untagged data; consumers conservative:
#   suppression only on EXPLICIT appraisal/inferred, standing-granting needs
#   EXPLICIT non-elevated evidence)
# EVALUATIVE_LEXICON — thick evaluative terms (evil, abusive, toxic, worthless...)

classify_triple_stance(subject, relation, obj, source_text)  # lexicon hits OVERRIDE LLM-proposed stance
classify_utterance_stance(text)
scope_unresolved_referent(subject, ...)   # "she is abusive" → "user's unnamed referent"/
                                          # "user's last partner"; NEVER fuzzy-binds to a named entity
classify_for_storage(...)                 # write-path entry point
effective_stance(metadata)                # read-side resolution incl. legacy default
capture_tone_from_level(tone_level)       # shutdown LLM path joins triples to the session
                                          # corpus entry's is_heavy_topic (unmatched → unknown)

# Write path: llm_fact_extractor triples carry "stance"; fact_extractor._clean_triple keeps
#   evaluative pronoun-subject triples user-scoped; memory_storage forwards stance+capture_tone
#   into fact metadata and GraphEdge.metadata; role subjects → verbatim entity_type="role"
#   graph nodes (bypass alias resolver)
# Consumers:
#   graph_utils.rank_expansion_candidates — excludes explicit appraisal/inferred edges ("evil" leak fix)
#   GraphEdge.to_natural_language — appraisals: "you described X as '...' (your words at the
#     time, DATE)"; settled: "you've consistently described..."; inferred: "(assistant inference)";
#     memory_retriever._present_fact_content applies the same rewrite at the retrieval boundary
#   cross_deduplicator._find_fact_contradictions — skips explicit-appraisal facts (perspectives coexist)
#   user_profile.add_fact — stores stance; explicit appraisals never enter quick profile;
#     deterministic lexicon backstop when no stance passed
#   graph_memory.add_relation — appraisal_days/appraisal_tones distinct-ISO-day tracking;
#     ≥3 distinct non-elevated days → settled=True (elevated/unknown days never count)
# Backfill: scripts/backfill_stance.py (dry-run default; refuses --apply while Daemon runs;
#   pre-image backups to data/backups/stance_backfill_<ts>/; hard sentinel: a `<name>|is|evil`
#   triple must classify as appraisal)
# Tests: tests/unit/test_stance_classifier.py, test_stance_write_path.py,
#   test_stance_consumers.py, test_appraisal_settledness.py, test_backfill_stance.py
```

---

## Thread Surfacing System [NEW 2026-03-23]

```python
# memory/thread_models.py — Pydantic data models
class ThreadType(str, Enum):
    COMMITMENT = "commitment"   # "I'll study for the exam"
    DEADLINE = "deadline"       # "exam next Tuesday"
    UNFINISHED = "unfinished"   # Topic started but not completed
    QUESTION = "question"       # Question not fully answered

class ThreadStatus(str, Enum):
    OPEN = "open"
    RESOLVED = "resolved"
    STALE = "stale"

class OpenThread(BaseModel):
    thread_id: str; topic: str; summary: str; status: ThreadStatus
    thread_type: ThreadType; urgency: float  # 0.0-1.0
    mentioned_at: float; last_referenced: float  # epoch
    resolution_hint: str; source_summary: str; deadline_date: Optional[str]

    def priority_score() -> float:
        """TYPE_PRIORITY[type] * urgency * recency_decay(14 days)"""
    def is_stale(stale_days=14, deadline_grace_hours=48) -> bool:
        """True if no reference in stale_days, or deadline_date passed + grace period."""
    def mark_resolved(resolution="") -> None
    def mark_stale() -> None
    def to_metadata() / from_metadata()   # ChromaDB flat primitives
    def to_dict() / from_dict()           # Full JSON serialization
    def to_embedding_text() -> str        # topic + summary for semantic matching

# TYPE_PRIORITY: deadline(1.0) > commitment(0.8) > question(0.6) > unfinished(0.4)


# memory/thread_store.py — ChromaDB-backed storage
class ThreadStore:
    def __init__(self, chroma_store=None):
        """Uses 'threads' collection. Delete-and-re-add for updates."""

    def store_thread(thread: OpenThread) -> Optional[str]:
        """Embed topic+summary, store in 'threads' collection. Returns doc_id."""

    def list_open_threads() -> List[OpenThread]:
        """Get all threads with OPEN status."""

    def get_top_threads(max_results=3, stale_days=None, deadline_grace_hours=None) -> List[OpenThread]:
        """Priority-ranked open threads for session surfacing.
        Lazy staleness: marks stale threads during retrieval."""

    def query_threads(query, n_results=5) -> List[OpenThread]:
        """Semantic search for threads matching a query."""

    def resolve_thread(thread_id, resolution="") -> bool:
        """Mark thread as resolved (delete-and-re-add pattern)."""

    def touch_thread(thread) -> bool:
        """Refresh last_referenced + persist. Called when a new extraction
        duplicates an already-open thread (dupe dropped, tracked thread kept live)."""

    def enforce_cap(max_open=None) -> int:
        """Prune lowest-priority threads when over cap. Returns count pruned."""

# Module-level duplicate helpers [NEW 2026-07-03 — duplicate-thread incident fix]:
#   _norm_keywords(text) — keyword set; keeps digit tokens ("Week 10" ≠ "Week 11");
#       the ONLY keyword normalizer (quick-resolve matching uses it too, 2026-07-05)
#   topics_equivalent(a, b) — strict near-subset topic match: identical sets, or
#       ≥2 shared keywords with ≥0.9 min-side AND ≥0.5 max-side coverage (a
#       1-keyword topic like "Taxes" is no longer a wildcard, 2026-07-05);
#       used to CASCADE a resolution to duplicate siblings
#   threads_duplicate(a, b) — looser: topics_equivalent OR topic+summary
#       Jaccard ≥0.6; used to DROP just-extracted dupes of open/resolved threads


# memory/thread_extractor.py — LLM-based extraction [ENHANCED 2026-07-03]
class ThreadExtractor:
    def __init__(self, model_manager=None):
        """Two-phase LLM approach: extraction + resolution detection."""

    async def extract_new_threads(session_conversations, open_threads=None) -> List[OpenThread]:
        """Extract open loops from session. Few-shot prompt, temp=0.0, cap 5 per session.
        Thread types: commitment, deadline, unfinished, question.
        Today's date injected into prompt for relative date resolution.
        open_threads rendered as ALREADY TRACKED (first 20) so the LLM doesn't
        re-extract a task that already has a thread (or was just resolved)."""

    async def detect_resolutions(session_conversations, open_threads) -> List[Tuple[str, str]]:
        """Detect which existing threads were resolved. Returns (thread_id, resolution) tuples.
        Only marks resolved with clear evidence, NOT just because thread wasn't mentioned.
        Prompt instructs the LLM to resolve EVERY duplicate thread a completion
        applies to, not just the closest match.
        Today's date injected for judging whether deadlines have passed."""


# Integration:
# - Shutdown: Phase B of process_shutdown_memory() (`_process_open_threads`) — extract new threads + resolve existing
# - Prompt: [UNRESOLVED THREADS] section (after [KNOWLEDGE GRAPH])
# - Collection: 'threads' in ChromaDB (14 total collections)
# - Builder: top threads retrieved via ThreadStore.get_top_threads() in build_prompt()

# Config (app_config.py):
THREAD_SURFACING_ENABLED = True
THREAD_MAX_OPEN = 50
THREAD_STALE_DAYS = 14
THREAD_DEADLINE_GRACE_HOURS = 48
THREAD_MAX_SURFACED = 3
THREAD_MODEL_ALIAS = ""     # empty = default model
```

---

## Fact Verification Gate **[NEW 2026-03-24]**

```python
# memory/fact_verification.py
class FactVerdict(str, Enum):
    STORE = "store"              # No conflict
    STORE_AND_FLAG = "store_and_flag"  # Store new, mark old superseded
    REJECT = "reject"            # Likely extraction error
    SKIP = "skip"                # Ephemeral relation

class FactVerifier:
    def __init__(self, chroma_store, model_manager=None):
        """Pre-storage conflict gate. Checks new facts against existing."""

    async def verify(subject, predicate, object_val, fact_text, source="conversation",
                      confidence=0.7, fact_scope="user") -> VerificationResult:
        """Flow: ephemeral check → candidate query → confirmation → user-trust override
        → entity-scope rejection → LLM adjudication → fallback trust-newer."""

# Integration:
# memory_storage.py: intercepts before add_fact()
# shutdown_processor.py: gates _extract_session_facts() and _extract_llm_facts()
# Old facts get superseded_by metadata — never deleted

# Config:
FACT_VERIFICATION_ENABLED = True
FACT_VERIFICATION_MAX_CANDIDATES = 10
```

---

## Proactive Context Surfacing **[NEW 2026-03-24]**

```python
# memory/context_surfacer.py + surfacing_models.py + surfacing_history.py
class ContextSurfacer:
    def __init__(graph_memory, entity_resolver, model_manager):
        """Cross-domain insight generation from knowledge graph."""

    async def generate_insights(query, max_insights=2) -> List[str]:
        """Star topology: classify entities by domain → find cross-domain bridges
        → novelty filter (72h cooldown) → single LLM call → session cache.
        Skips if graph < 20 nodes or < 15 edges."""

# Models (surfacing_models.py):
# DomainEntity, DomainCluster, CrossDomainCandidate, ProactiveInsight

# Integration:
# gatherer_knowledge.py → get_proactive_insights() → context_surfacer.generate_insights()
# Prompt: [PROACTIVE INSIGHTS] after [UNRESOLVED THREADS]
# Parallel task in build_prompt(); suppressed when _distress_active (2026-08-05)

# Config:
PROACTIVE_SURFACING_ENABLED = True
PROACTIVE_SURFACING_COOLDOWN_HOURS = 72
PROACTIVE_SURFACING_MAX_INSIGHTS = 2
```

---

## Uncertainty Detector **[NEW 2026-04]**

```python
# core/uncertainty_detector.py
class UncertaintyDetector:
    def detect(response, embedder=None, semantic_threshold=0.70, max_length=400) -> UncertaintyResult:   # (static)
        """Dual-layer detection of 'I don't know' responses:
        Layer 1: Keyword regex (~18 compiled patterns, confidence 0.75-0.90)
        Layer 2: Semantic embedding (8 pre-embedded anchor sentences, cosine threshold 0.70)
        Length guard: strips hedge prefixes, skips if substantive content > 400 chars.
        Returns: UncertaintyResult(is_uncertain, confidence, method, matched_pattern)"""

# Integration:
# gui/handlers.py: after standard streaming, if flagged AND enabled, retries via agentic search
# OFF by default since 2026-08-28 (config `uncertainty_fallback.enabled: false`) — detection
# still runs for telemetry but the retry does not fire.
# Single boolean prevents infinite retry; only fires on non-agentic responses
# Provenance (when it fires): response_mode="uncertainty-fallback"

# Config (config/config.yaml `uncertainty_fallback:`; code default and shipped value are both off):
UNCERTAINTY_FALLBACK_ENABLED = False
UNCERTAINTY_SEMANTIC_THRESHOLD = 0.70
UNCERTAINTY_MAX_LENGTH = 400
```

---

## Delivery Revisions, Figure Check, Post-Response Hooks **[NEW 2026-10-25]**

```python
# gui/handlers.py
async def _apply_delivery_revisions(ctx, response_text, *, source_material="", regenerate_fn=None) -> str:
    # order: raw tool-marker guard -> _apply_figure_check -> _record_citation_drift (log-only)
    #        -> grounding check -> personal-claim check; each fails open; display == storage.

# core/figure_check.py (pure code, no model call) — every number/time the reply states about the user, the
# conversation, the user's data or Daemon is COPIED (in a context source) / DERIVED (clock or timestamp gap, weekday,
# sum/difference, list count, unit conversion) / UNSUPPORTED.
def extract_figures(reply) -> list[Figure]
def build_source_pool(raw_context, history, source_material, now, user_text=...) -> list[SourceItem]
def check_reply(reply, pool, now, ..., day_anchors=None) -> FigureReport
def apply_corrections(reply, report, correct_classes) -> (revised, n_corrected)
# config.yaml `figure_check:` — enabled; correct_classes (shipped elapsed_precise, weekday_date: the only edits);
#   log_classes (elapsed_vague, elapsed_unconfirmed, copied_mismatch, unsupported, cross_owner_date,
#   unsupported_detail, stale_day_count: recorded, never edited); min_referent_overlap.
# Findings -> logs/checker_findings.jsonl via utils/checker_findings.record_finding (local-only, rotated, probes excluded,
#   turn_telemetry.checker_findings_enabled). Turn-record receipts: figure_check_status/_findings/_corrected/_nlp.

# core/orchestrator.py — one ordered registry shared by the GUI dispatcher and process_user_query:
POST_RESPONSE_HOOKS = [("turn_telemetry", ...), ("search_worthy_teach", ...), ("escalation_record_response", ...),
                       ("post_response_detectors", ...), ("thread_dispute", ...),
                       ("day_count_anchors", ...),   # [2026-10-27] user text only -> data/day_count_anchors.json
                       ("session_location", ...)]    # [2026-10-27] per-turn move extraction off the prompt path
def run_post_response_hooks(ctx: PostResponseHookContext) -> None

# memory/day_count_anchors.py — dated day counts (config.yaml `day_counts:` enabled / max_lines 3 / max_age_days 400 /
#   store_path data/day_count_anchors.json; schema_version, safe_json). record_from_user_text(text, now) is the writer;
#   supply_lines(...) feeds the builder's [YOUR DAY COUNTS] (<= 3 lines, relevance-gated, already projected to today).

# core/context_pipeline.py — STM analysis cap: stm.timeout_s (STM_TIMEOUT_S, shipped 5.0, read live); on timeout the
#   turn has no [SHORT-TERM CONTEXT SUMMARY].
```

## Response Planner **[NEW 2026-04]**

```python
# core/response_planner.py
class ResponsePlan(BaseModel):
    key_points: List[str]; dropped_points: List[str]; tone: str; avoid: List[str]; strategy: str
    raw_llm_output: str; planner_source: str; planner_model: str; context_digest_sha256: str ...  # see class for full field list

class ReviewResult(BaseModel):
    passes: bool; confidence: float; issues: List[str]; suggestion: str

class ResponsePlanner:
    def __init__(self, model_manager)

    @staticmethod
    def should_plan(context) -> bool:
        """Skips for: small-talk, crisis/elevated/concern tone (CONCERN = LIGHT SUPPORT mode, a plan contradicts it — 2026-08-05), CASUAL_SOCIAL intent, <8 word queries, disabled config."""

    @staticmethod
    def build_context_digest(prompt_context, *, max_chars=6000, max_section_chars=1200) -> tuple[str, List[str]]:
        """Bounded digest of the FINAL gathered prompt context (2026-09-02); returns (digest, section names)."""

    async def create_plan(self, query, context, *, context_digest="", context_sections=None) -> Optional[ResponsePlan]:
        """Lightweight LLM call (~200 tokens, 5s timeout) → ResponsePlan; None on any failure."""

    async def review_answer(self, plan, response, query) -> Optional[ReviewResult]:
        """Post-answer review (~200 tokens). LOG-ONLY since 2026-08-28: the verdict is recorded to
        telemetry/findings but a failed review NEVER retries or replaces the response."""

# Integration:
# orchestrator.build_full_prompt(): the planner runs AFTER build_prompt_from_context() (since 2026-09-02),
#   from ResponsePlanner.build_context_digest(prompt_ctx); the plan is injected into the system prompt tail.
# gui/handlers.py: review gate runs after streaming, record-only (checker_findings "review", mode log_only)

# Config (config.yaml `response_planning:`; code default / shipped value where they differ):
RESPONSE_PLANNING_ENABLED = True       # code default True; shipped true
RESPONSE_PLANNING_MODEL = None         # code default None → active model; shipped gpt-4o-mini
RESPONSE_PLANNING_MAX_TOKENS = 200
RESPONSE_PLANNING_TIMEOUT = 5.0
RESPONSE_REVIEW_ENABLED = True
RESPONSE_REVIEW_CONFIDENCE_THRESHOLD = 0.80   # code default; shipped review_confidence_threshold: 0.9 (only gates the warning log now)
```

---

## Memory Staleness System **[NEW 2026-03-25]**

```python
# memory/claim_tracker.py
class ClaimKey(BaseModel):
    subject: str; relation: str; claim_hash: str  # MD5[:12]

class ClaimIndex:
    """Reverse index: claim_hash → [doc_ids], doc_id → [claim_hashes]"""

    def add_claims(doc_id, collection, claims): ...
    def cascade_staleness(claim_key, chroma_store=None) -> List[str]:
        """Find affected docs, recompute staleness_ratio, update ChromaDB metadata."""
    def save() / load(): ...  # JSON at data/claim_index.json

def canonicalize_claim(subject, relation, entity_resolver=None) -> ClaimKey
def extract_claims_from_text(text, entity_resolver=None) -> List[ClaimKey]

# Scoring (memory_scorer.py step 12):
# penalty = ratio * 0.15; if ratio >= 0.8: *= 2.0; reflections *= 0.6; cap 0.4

# Prompt prefix (builder.py):
# staleness_ratio >= 0.6 → "[HISTORICAL — PARTIALLY OUTDATED] ..."

# Cascade triggers:
# 1. Orchestrator: after correction detection
#    [2026-08-23] This whole post-response pipeline (corrections/confirmations → truth events →
#    staleness cascade) was DEAD on the GUI path (only the unused process_user_query ran it —
#    same class as the 08-18 escalation bug): orchestrator.run_post_response_detectors() is now
#    PUBLIC and called per turn from gui/handlers._write_turn_telemetry. New terse-numeric-swap
#    correction pattern ("6 weeks off vryalr not 1.") + detect_correction_signal() (message-level,
#    fact-list-independent). Tests: tests/unit/test_correction_gui_wiring.py
# 2. Cross-deduplicator: after contradiction clusters (losers SUPERSEDED, not deleted [2026-08-03])
# 3. Shutdown: claims extracted at summary creation time

# Narrative staleness flag [2026-08-23] — utils/narrative_staleness.py (NEW):
# detect_correction_signal() ≥ 0.6 → mark_stale() (atomic data/narrative_stale.json, keeps
# EARLIEST mark); corpus_manager.get_narrative_context() appends a CAUTION line while
# is_stale(narrative_mtime); a fresh narrative save clear()s it — corrected claims stop
# re-entering prompts via stale [TEMPORAL GROUNDING]. Lenient derived state (corrupt = not
# stale, never raises). Tests: tests/unit/test_narrative_staleness.py

# Config:
STALENESS_ENABLED = True
STALENESS_WEIGHT = 0.15
STALENESS_MAX_PENALTY = 0.4

# Migration: python scripts/migrate_claims.py [--dry-run]
```

---

## Implementation Tracking **[NEW 2026-03-24]**

```python
# knowledge/implementation_detector.py
class DetectionResult(BaseModel):
    proposal_id: str; confidence: float; status: str; evidence: str; file_existence_ratio: float
    code_match_ratio: float; git_match_score: float; llm_adjusted: bool; skipped_reason: str

class ImplementationDetector:
    def detect_single(self, proposal, lightweight=False) -> DetectionResult:   # sync
        """4-stage: file existence → code grep → git history → LLM judgment (borderline only).
        Lightweight = stage 1 only (~50ms). Cooldown prevents re-checking (86400s)."""

    async def detect_batch(self, proposals, lightweight=False) -> List[DetectionResult]:
        """Batch with cooldown respect."""

# Confidence: confirmed (≥0.85), likely (≥0.60), uncertain (≥0.30), not_implemented (<0.30)

# Integration:
# Shutdown: Phase B of process_shutdown_memory() (`_check_implementation_tracking`, lightweight file-existence check)
# CLI: python main.py check-proposals [--id UUID] [--verbose]
# GUI: "Check Implementation" button (batch), "Check This" (single), badges

# Config:
IMPL_TRACKING_ENABLED = True
IMPL_TRACKING_COOLDOWN = 86400
```

---

## Session-Start Codebase Diff + Feature Inventory **[NEW 2026-03-24]**

```python
# gatherer_knowledge.py:get_codebase_changes() — git log/diff/status since last session
# formatter.py:_build_feature_inventory() — compact 4-line enabled features summary

# Prompt sections:
# [CODEBASE CHANGES SINCE LAST SESSION] — first message only
# [ACTIVE FEATURES] — always present
# Placed after [USER PROFILE] before [TIME CONTEXT]

# Orchestrator: ## CODEBASE CHANGE AWARENESS system prompt (first message only)
# Codebase changes gathered BEFORE small-talk fork (even "Yo" gets change awareness)

# Config:
SESSION_DIFF_ENABLED = True        # config.yaml session_diff.enabled: true; forced False in DAEMON_MODE=user (the shipped mode)
SESSION_DIFF_MAX_COMMITTED = 20    # max committed-change entries
SESSION_DIFF_MAX_UNCOMMITTED = 20  # max uncommitted-change entries
```

---

## Configuration Constants

```python
# config/app_config.py

# Paths (from config.yaml `memory` section; env vars can override)
CORPUS_FILE = "./data/corpus_v4.json"
CHROMA_PATH = "./data/chroma_db_v4"

# Token budgets (model-aware — see config.yaml token_budget: section)
# Auto-computed: context_window * PROMPT_TOKEN_BUDGET_CONTEXT_FRACTION (token_budget.context_fraction = 0.12),
# clamped to [floor, ceiling]; API-model budgets are additionally capped at PROMPT_TOKEN_BUDGET_DEFAULT
# (the fraction can only lower it); local models use PROMPT_TOKEN_BUDGET_LOCAL
# Override: PROMPT_TOKEN_BUDGET=10000 env var forces a specific value
PROMPT_TOKEN_BUDGET_DEFAULT = 10000   # API models default (deployed config.yaml token_budget.default)
PROMPT_TOKEN_BUDGET_LOCAL = 12000     # Local model cap
PROMPT_TOKEN_BUDGET_FLOOR = 8000      # Minimum budget
PROMPT_TOKEN_BUDGET_CEILING = 16000   # Maximum budget
# PROMPT_MIN_RECENT_FLOOR = 5  — defined in core/prompt/builder.py (not app_config.py)
# Floors are survival MINIMUMS: recent conversations 5, summaries 2 (prompt_min_summaries_floor), reflections 1
#   (prompt_min_reflections_floor); the budget RESERVES their tokens (FLOOR_PROTECTED_SECTIONS,
#   memory.prompt_floor_reserve_max_share = 0.25) so trimming never cuts below them
# PROMPT_MAX_MEMS / PROMPT_MAX_RECENT — also defined in core/prompt/builder.py via _cfg_int("prompt_max_mems", ...)
#   (config.yaml `memory:`): code defaults prompt_max_recent 15, prompt_max_mems 15, prompt_max_semantic 8; SHIPPED config.yaml: prompt_max_mems 30,
#   prompt_max_recent 10, prompt_max_semantic 15. Not env-driven.

# Decay & scoring
RECENCY_DECAY_RATE = 0.05
# Truth scoring: TRUTH_SCORER_* constants (config.yaml `truth_scorer:`) — INITIAL_SCORE, CONFIRMED_BOOST,
#   CORRECTION_PENALTY, CONTRADICTION_PENALTY, DECAY_RATE (per week), DECAY_FLOOR; read config/app_config.py

# Gating thresholds
GATE_REL_THRESHOLD = 0.18            # MiniLM space (wiki/semantic-chunk gate paths)
GATE_REL_THRESHOLD_RETRIEVAL = 0.60  # bge space (memory/summary gating; deictic floor 0.61)
# processing/gate_system.py (module-level, NOT app_config): DEFAULT_THRESHOLD = env GATE_COSINE_THRESHOLD (0.50);
#   env GATE_FORCED_FLOOR_MARGIN (0.05) [2026-08-23] forced-minimum backfill quality floor: never force items below threshold − margin

# Collection boosts (live config.yaml memory.collection_boosts)
COLLECTION_BOOSTS = {
    "facts": 0.1,
    "summaries": 0.1,
    "conversations": 0.3,
    "semantic": 0.05,
    "wiki": 0.05,
    "daemon_self_notes": -0.05,
}

# Score weights — LIVE values from config.yaml gating.score_weights (sum to 1.0).
# Overridable per-intent via IntentClassifier. The 0.35/0.25/0.20 vector in
# app_config.py is only a fallback when the YAML key is absent (it isn't → dead).
SCORE_WEIGHTS = {
    "relevance": 0.30,
    "recency": 0.22,
    "truth": 0.18,
    "importance": 0.05,
    "continuity": 0.10,
    "topic_match": 0.10,   # USED (multiplied)
    "structure": 0.05,     # in dict but UNUSED — structure is additive (0.15 * density_alignment)
}

# Intent Classifier [NEW 2026-02-15]
INTENT_ENABLED = True
INTENT_STM_REFINEMENT_THRESHOLD = 0.50

# Entity Facts [NEW 2026-03]
ENTITY_FACTS_ENABLED = True              # Toggle entity fact extraction
ENTITY_FACTS_PER_TURN_CAP = 4           # Max entity facts per turn
USER_FACTS_PER_TURN_CAP = 6             # Max user facts per turn
ENTITY_FACT_MIN_CONFIDENCE = 0.55        # Min confidence for entity facts

# Ephemeral Fact Filtering [NEW 2026-05]
PROFILE_EPHEMERAL_RELATIONS = [...]      # Config-driven list (mood, feelings, location, etc.)
PROFILE_EPHEMERAL_TTL_HOURS = 24         # Stale ephemeral facts excluded from retrieval
PROFILE_EPHEMERAL_MAX_HISTORY = 20       # Max historical entries per ephemeral relation

# Schedule Extraction [NEW 2026-05]
SCHEDULE_EXTRACTION_ENABLED = True       # Toggle schedule pattern detection in fact extraction
SCHEDULE_PROMPT_MAX_EVENTS = 10          # Max events in [UPCOMING SCHEDULE] section (shipped config.yaml prompt_max_events: 10)
SCHEDULE_PROMPT_LOOKAHEAD_DAYS = 7       # Days ahead to show in upcoming schedule
# 5 patterns: work_schedule, class_schedule, exam_date, shift_pattern, day_off
# Stored as facts with fact_type="schedule" metadata
# Time normalization: utils/temporal_resolver.py — normalize_time_range(), expand_day_abbreviations(), resolve_date_expression()
# Supersession: same kind + same day → old fact marked superseded via FactVerifier._check_schedule_supersession()
# Tests: tests/unit/test_schedule_extraction.py

# Knowledge Graph [NEW 2026-03]
KNOWLEDGE_GRAPH_ENABLED = True           # Toggle knowledge graph system
KNOWLEDGE_GRAPH_RETRIEVAL_DEPTH = 2      # BFS traversal depth (config.yaml knowledge_graph.retrieval_depth)
GRAPH_SCORING_BOOST_ENABLED = True       # Graph-boosted memory scoring
GRAPH_SCORING_BOOST_CAP = 0.15          # Max graph bonus (0.05 per entity)
GRAPH_QUERY_EXPANSION_ENABLED = True     # Append neighbors to search query
GRAPH_QUERY_EXPANSION_MAX_TERMS = 8      # Max neighbor names appended
# GRAPH_EXPANSION_MIN_MENTIONS = 2       # [2026-08-23] (env var in memory/graph_utils.py, not app_config) evidence bar for expansion candidates: single-mention nodes never become expansion terms (env-overridable in graph_utils.py; 0 disables)

# Personal Notes Gate [NEW 2026-03-20]
PERSONAL_NOTES_GATE_THRESHOLD = 0.60     # Post-gate threshold for Obsidian notes (config.yaml obsidian.gate_threshold)

# Thread Surfacing [NEW 2026-03-23]
THREAD_SURFACING_ENABLED = True          # Toggle thread extraction/surfacing
THREAD_MAX_OPEN = 50                     # Max open threads before pruning
THREAD_STALE_DAYS = 14                   # Days without reference before stale
THREAD_DEADLINE_GRACE_HOURS = 48         # Hours past deadline before stale
THREAD_MAX_SURFACED = 3                  # Max threads in prompt
THREAD_MODEL_ALIAS = ""                  # LLM alias for extraction (empty = default)

# Fact Verification [NEW 2026-03-24]
FACT_VERIFICATION_ENABLED = True
FACT_VERIFICATION_LLM_ENABLED = True
FACT_VERIFICATION_MODEL = "gpt-4o-mini"
FACT_VERIFICATION_USER_TRUST_THRESHOLD = 0.85
FACT_VERIFICATION_MAX_CANDIDATES = 10

# Proactive Context Surfacing [NEW 2026-03-24] [OPT 2026-05-22]
PROACTIVE_SURFACING_ENABLED = True
PROACTIVE_SURFACING_COOLDOWN_HOURS = 72
PROACTIVE_SURFACING_MAX_INSIGHTS = 2
# Non-blocking: first message fires background warmup, insights appear from message 2+

# Memory Staleness [NEW 2026-03-25]
STALENESS_ENABLED = True
STALENESS_WEIGHT = 0.15
STALENESS_MAX_PENALTY = 0.4
STALENESS_STEEP_THRESHOLD = 0.8
STALENESS_HISTORICAL_THRESHOLD = 0.6
STALENESS_INDEX_PATH = "data/claim_index.json"

# Implementation Tracking [NEW 2026-03-24]
IMPL_TRACKING_ENABLED = True
IMPL_TRACKING_COOLDOWN = 86400          # seconds between re-checks

# Memory Expansion [NEW 2026-03-26]
EXPAND_MEMORY_ENABLED = True            # Toggle expand_memory agentic tool
EXPAND_MAX_PER_SESSION = 3             # Max expansions per agentic session
EXPAND_MAX_WINDOW = 5                  # Max temporal window (±N turns)
# MemoryExpander.expand(memory_id, window=3, collection) — the default window is the method's own param, not a constant
EXPAND_ANCHOR_CHAR_LIMIT = 600        # Char limit for anchor document
EXPAND_CONTEXT_CHAR_LIMIT = 300       # Char limit for context documents
EXPAND_ANCHOR_CHAR_LIMIT_LONG = 3000  # Long-form collections (obsidian_notes, reference_docs)
EXPAND_CONTEXT_CHAR_LIMIT_LONG = 2000 # Long-form context limit

# Visual Memory [NEW 2026-05]
VISUAL_MEMORY_ENABLED = True             # live config.yaml: enabled: true (app_config default False)
VISUAL_MEMORY_CLIP_MODEL = "ViT-B-32-quickgelu"   # OpenCLIP model for image/text embedding (512-dim)
VISUAL_MEMORY_MAX_IMAGES = 3            # Max images in prompt (max_images_prompt)
VISUAL_MEMORY_CAPTION_MODEL = "gpt-4o-mini"  # Vision LLM for captions
VISUAL_MEMORY_INDEX_PATH = "data/clip_index.faiss"  # CLIP vector index path
VISUAL_MEMORY_SIMILARITY_THRESHOLD = 0.20
# SHA-256 content dedup on ingestion (pipeline-level, no config flag)
# Retrieval: entity-gated (only fires when query mentions an entity with stored images)
# Backfill: scripts/backfill_visual_entities.py (profile-aware re-captioning + entity tagging)

# Skill Activation [NEW 2026-05]
SKILL_ACTIVATION_ENABLED = True          # Toggle post-retrieval skill filtering
SKILL_ACTIVATION_MAX_SKILLS = 3          # Max skills surfaced per turn
SKILL_ACTIVATION_MIN_SCORE = 0.25        # Minimum relevance score threshold
SKILL_ACTIVATION_COOLDOWN_HOURS = 48.0   # Hours before re-surfacing same skill
SKILL_ACTIVATION_FETCH_MULTIPLIER = 3    # Over-fetch factor (fetch N*max, filter to max)
SKILL_ACTIVATION_STM_BONUS = 0.10        # Relevance bonus for STM topic match
SKILL_ACTIVATION_USE_STM = True          # Enable STM topic bonus
# Suppressed intents: EMOTIONAL_SUPPORT, CASUAL_SOCIAL → no skills surfaced
# Cooldown store: data/skill_cooldown.json (JSON-backed TTL tracking)

# API Trusted Hosts [NEW 2026-09-14]
API_ALLOWED_HOSTS = []  # config.yaml api.allowed_hosts — exact hostnames/IPs trusted as a Host header beyond loopback (e.g. a Tailscale address); api.host trusted automatically when specific/non-wildcard

# Config Schema Validation [NEW 2026-05-10]
# config/schema.py — Pydantic v2 validation for config.yaml (one model per YAML section; DaemonConfig is the root)
# Validates at startup after YAML load, before constant extraction
# validate_config(config) → returns dict unchanged or sys.exit(1) with errors

# LLM Compression [NEW 2026-03-26] [OPT 2026-05-22]
LLM_COMPRESSION_ENABLED = False        # OFF (config.yaml llm_compression.enabled: false); LLM compression of heavily oversized items
LLM_COMPRESSION_MODEL = "gpt-4o-mini"  # Model for compression calls
LLM_COMPRESSION_TIMEOUT = 3.0          # Per-item timeout (seconds)
LLM_COMPRESSION_RATIO_THRESHOLD = 3.0  # Only compress items >= 3x over token limit
LLM_COMPRESSION_MAX_BATCH = 8          # Max items to compress per request (cost guard)
# Items > 6x target tokens skip LLM compression entirely (middle-out handles them instantly)

# Citation & Provenance [NEW 2026-03-26]
PROVENANCE_ENABLED = True              # Toggle provenance metadata on interactions
PROVENANCE_THINKING_MAX_CHARS = 4000   # Max chars for thinking block in metadata

# Uncertainty Fallback [NEW 2026-04]
UNCERTAINTY_FALLBACK_ENABLED = False   # OFF since 2026-08-28 (config.yaml uncertainty_fallback.enabled); retry uncertain responses via agentic search
UNCERTAINTY_SEMANTIC_THRESHOLD = 0.70  # Cosine sim threshold for semantic anchor match
UNCERTAINTY_MAX_LENGTH = 400           # Skip detection for responses longer than this

# Response Planning [NEW 2026-04]
RESPONSE_PLANNING_ENABLED = True       # Pre-answer plan from query + context signals
RESPONSE_PLANNING_MODEL = "gpt-4o-mini"  # live config.yaml (None → active model)
RESPONSE_PLANNING_MAX_TOKENS = 200     # Plan LLM call budget
RESPONSE_PLANNING_TIMEOUT = 5.0        # Seconds before plan skipped
RESPONSE_REVIEW_ENABLED = True         # Post-answer review against plan — LOG-ONLY (never retries/replaces the reply)
RESPONSE_REVIEW_MODEL = "gpt-4o-mini"  # live config.yaml (None → active model)
RESPONSE_REVIEW_MAX_TOKENS = 200       # Review LLM call budget
RESPONSE_REVIEW_CONFIDENCE_THRESHOLD = 0.90  # live config.yaml (app_config default 0.80)
RESPONSE_REVIEW_TIMEOUT = 5.0         # Seconds before review skipped

# Personality / Operating Principles (file-based) [NEW 2026-03-26]
PERSONALITY_DEFAULT_PATH = "config/prompts/default_personality.txt"
PERSONALITY_CUSTOM_PATH = <data root>/custom_personality.txt   # resolved at call time (get_personality_custom_path(), BC-82)
OPERATING_PRINCIPLES_PATH = "config/prompts/operating_principles.txt"
PERSONALITY_MAX_CHARS = 15000          # Hard cap on personality text

# Summarization: cadence is read from env SUMMARY_EVERY_N (memory/memory_coordinator.py; also written by
#   gui/settings_core.py) over the config value; there is no app_config constant. Shutdown summaries are
#   ShutdownProcessor.summarize_uncovered_blocks (content-time watermark, memory/summary_coverage.py), at most
#   SUMMARY_MAX_BLOCKS_PER_SHUTDOWN (env, default 1; defined in memory/shutdown_processor.py) per shutdown.

# Insight / Evidence-Assembly Mode [NEW 2026-08-23] (YAML: insight_mode: → schema.py InsightModeSection)
INSIGHT_MODE_ENABLED = True            # Master toggle
INSIGHT_MAX_FACETS = 6                 # Facet queries per decomposition (incl. mandatory counter-evidence facet)
INSIGHT_PER_FACET_CAP = 10             # Evidence items per facet
INSIGHT_TOTAL_EVIDENCE_CAP = 80        # Global evidence cap
INSIGHT_EVIDENCE_SNIPPET_CHARS = 280   # Per-item snippet length
INSIGHT_KEYWORD_SCAN_MAX = 50          # Max corpus keyword-scan hits
INSIGHT_EXPAND_TOP_K = 3               # Top conversation hits expanded via MemoryExpander
INSIGHT_EXPAND_WINDOW = 2              # Expansion window per hit
INSIGHT_DECOMPOSE_MAX_TOKENS = 700     # Facet-decomposition LLM budget
INSIGHT_SYNTHESIS_MAX_TOKENS = 4200    # Synthesis LLM budget
INSIGHT_SWEEP_TIMEOUT_S = 45           # Sweep timeout (partial results returned)
INSIGHT_OFFER_ENABLED = True           # Consent-offer arming (max 1/session)
INSIGHT_DOC_ON_AGREEMENT = True        # Save doc on agree/partial assessment

# Stance / Epistemic Tagging [NEW 2026-08-23] — memory/stance_classifier.py (no YAML section;
# single-source deterministic core). Stances: objective/appraisal/reported/inferred/unknown;
# LEGACY_STANCE_DEFAULT = "unknown" (untagged data — consumers act conservatively).
# Backfill: scripts/backfill_stance.py (dry-run default, daemon-guard, pre-image backups)

# Factual-Grounding Floor [NEW 2026-08-28] (YAML: grounding_check: → GROUNDING_* constants)
GROUNDING_CHECK_ENABLED = True         # Post-generation check, ALL tones (review gate skips CONCERN+)
GROUNDING_CONFIDENCE_THRESHOLD = 0.85  # Verifier confidence required to flag a claim for correction
GROUNDING_TIMEOUT_S = 5.0              # Verifier timeout — fail-open (never blocks the shown reply)
GROUNDING_MIN_RESPONSE_CHARS = 40      # Skip tiny replies
GROUNDING_FALLBACK_CLAIM_OVERLAP_THRESHOLD = 0.8  # min content-token overlap to locate a reworded claim
GROUNDING_FALLBACK_MIN_CLAIM_TOKENS = 3           # below this, claims are located by containment only
# core/grounding_check.py: claim-shape prefilter → gpt-4o-mini verifier (head+tail 2500+2500 query
# slices so pasted source docs are visible; advice-shaped "please verify" verdicts demoted to
# no-flag) → log_only (default) records the verdict only; correct mode buffers and delivers either
# the integrated rewrite or the spliced/standalone fallback, with gentle wording at CONCERN+.

# Autonomous Curation Engine [NEW 2026-08-28] (YAML: curation: → memory/curation/; SPA 🧹 view)
# Shutdown-phase scan by deployed-predicate curators (error sentinels, junk facts, stream
# artifacts, temporal staleness); quarantine-not-delete; sentinel batch-abort; anomaly halt;
# ceiling curation.max_mode="queue" (auto locked). API: api/routes/curation.py.
# Docs: docs/AUTONOMOUS_CURATION_DESIGN.md.

# Pattern Analysis [NEW 2026-08-29] (YAML: pattern_analysis: → PATTERN_* constants)
PATTERN_ANALYSIS_ENABLED = True        # Deterministic engine + insight pattern_temporal facet
PATTERN_DEFAULT_WINDOW_DAYS = 90       # When the request names no window
PATTERN_MAX_EXEMPLARS = 12             # Exemplar quotes carried into synthesis
PATTERN_KEYWORD_HIT_CAP = 5000         # Corpus keyword-scan ceiling for counting
# memory/pattern_engine.py: counts/streaks/gaps/trend by dimension × bucket; the model
# narrates COMPUTED numbers (never recounts). ON-DEMAND ONLY — no proactive surfacing.
# Docs: docs/PATTERN_ANALYSIS.md.

# Longitudinal deliberation [NEW 2026-08-31] (core/insight/coordinator.py + deliberation.py)
# insight_mode.planner_model = null   # planner/recovery JSON model; null → review model → active
#   (strict-JSON contract planning on the voice model timed out at 35s — 3/3 live turns)
# Coordinator timeouts: planner 35s → compact recovery (12s) → structural fallback → honest
# insufficient; adapters 25s each (pubmed concurrency 2); assessor 75s (disable_reasoning).
# co_occurrence: ≥2 named series over weekly buckets (explicit ISO or relative "last two weeks"
# windows); series recover from the request's conjunction if the planner omits them; user source
# restrictions ("use my corpus and notes") enforced deterministically. Windowed specs get a
# date-range retrieval arm (notes/facts by CONTENT date, even-sampled) + in-window accounting.
# Fail-honest: internal required channel with 0 items demotes supported→insufficient.
# Degenerate-stream guard: ResponseParser.looks_degenerate_stream in sanitize_for_storage +
# 240s/repetition watchdog on the insight synthesis stream. Resend of a completed identical
# turn within 300s serves the STORED reply (ingress guard).

# Escalation de-escalation [2026-08-28] (YAML: escalation_tracker.distress_grounding_max = 3)
# Floored (distress_sticky_floor) turns HOLD consecutive_distress_count (never increment);
# sustained-distress GROUNDING steps down to GENTLE_REENGAGEMENT after the budget; floor STAGE
# disabled once TONE_FLOOR_CHAIN_MAX spent (allow_sticky_floor threading).

# Models
DEFAULT_MODEL_NAME = config.get("models", {}).get("default", "llama")   # code fallback; the model actually used is `models.active` in config.yaml (owner-switchable, Settings)
# API alias registry: models/model_manager.py `API_MODEL_ALIASES` (alias -> OpenRouter slug) — read the dict
#   for the current list instead of copying it here. Examples of the alias style: gpt-4o-mini, gpt-6-astra (alias gpt-6),
#   claude-opus, claude-fable-5.1 (alias fable-5.1), sonnet-4.5, haiku-4.5, deepseek-v4, kimi-k3 (alias kimi-3), glm-5.2.
# A REGISTERED slug is answered from its MODEL_CAPABILITIES row; the substring heuristics only answer
#   for a slug with no row. Rows may also declare request-shape constraints a route ENFORCES with
#   HTTP 400: forced_top_p, reasoning_mandatory (off-switch -> low effort + exclude, built only by
#   reasoning_request_config()), forced_tool_choice=False (resolve_tool_choice() sends "auto").
#   The catalog cannot show these: scripts/probe_model_request_shapes.py (dry run; --run spends credits).
# Capability truth: MODEL_CAPABILITIES (single source of truth, keyed by full slug) — the four
#   supports_* classifiers derive from it; pinned by tests/unit/test_model_capability_wiring.py +
#   scripts/verify_model_capabilities_live.py (validates vs OpenRouter's live /models).
```

---

## Common Patterns (Copy-Paste Templates)

### Adding a new memory collection:
```python
# 1. memory/storage/multi_collection_chroma_store.py - add the name to the self.collections dict in
#    __init__ (14 collections today; there is no COLLECTIONS list; opened lazily via _get_collection)
self.collections = {..., 'new_type': None}

# 2. (only if a new enum member is wanted) memory/memory_interface.py - class MemoryType(Enum)
#    (NOT corpus_manager.py)

# 3. memory/memory_retriever.py - handle in the get_memories() pipeline
new_type_results = self.chroma_store.query_collection("new_type", query, ...)   # see the def for the full params

# 4. memory/memory_coordinator.py - add delegation wrapper (if new public method needed)
async def get_new_type(self, query, limit=10):
    return await self._retriever.get_new_type(query, limit)

# 5. core/prompt/formatter.py - render the section; ALSO add a PRIORITY_ORDER row
#    or the budget cannot meter/trim it (PRIORITY_ORDER is in core/prompt/token_manager.py, the
#    table TokenManager uses; parity test: tests/unit/test_budget_meters_rendered_sections.py)
```

### Testing a method:
```python
# tests/unit/test_*.py
def test_method_name(coordinator):
    # Setup
    input_data = {...}
    expected = {...}

    # Execute
    result = coordinator.method(input_data)

    # Assert
    assert result == expected
```

### Adding logging:
```python
from utils.logging_utils import get_logger
logger = get_logger(__name__)

logger.debug(f"Details: {variable}")
logger.info("Important milestone")
logger.warning("Unusual condition")
logger.error(f"Error occurred: {e}")
```

---

## Critical Formulas (Quick Lookup)

```python
# Recency decay (standard, production): ACTIVE-DAY decay — days the user was actually active, not calendar time
recency = time_manager.calculate_active_day_decay(ts, RECENCY_DECAY_RATE)   # 1.0 / (1.0 + 0.05 * active_days)
# Hourly decay 1.0 / (1.0 + 0.05 * age_hours) is only the fallback when no time_manager is wired

# Two-regime temporal decay [UPDATED 2026-05]
# Small anchor (<=48h, "today"/"yesterday") — flat plateau + grace zone:
recency = 1.0 - (age_hours / temporal_anchor) * 0.15   # within window (1.0→0.85)
# grace zone up to 1.5x anchor: 0.85 - grace_frac * 0.15 (gentle taper to 0.70)
recency = 0.70 / (1.0 + 0.05 * (age_hours - 1.5 * temporal_anchor))  # past grace
# Large anchor (>48h, "last week"/"last month") — sqrt ramp, peak at anchor:
floor = max(0.60, 1.0 - temporal_anchor / 500.0)
recency = floor + (1.0 - floor) * sqrt(age_hours / temporal_anchor)  # within window
recency = 1.0 / (1.0 + 0.05 * (age_hours - temporal_anchor))         # outside

# Truth (evidence-based via TruthScorer) [UPDATED 2026-03]
# Initial (TRUTH_SCORER_SOURCE_SCORES): user_stated=0.80, corrected=0.85,
#   llm_extracted=0.70, inferred=0.50 (unknown source → 0.70)
# Confirmation: +0.08, Correction: -0.25, Contradiction: -0.15
# Time decay: truth -= (weeks_since_confirmed * 0.02), floor 0.30
truth = TruthScorer.compute_effective_truth(metadata)

# Continuity score (tokens stemmed via _stem() for overlap matching)
continuity = (0.1 if age < 10min else 0) + (0.3 * token_overlap_ratio)
# + tag-keyword bonus: 0.15 * min(tag_hits, 3) / 3.0 when query stems match memory tags

# Structural alignment
alignment = 1.0 - min(1.0, abs(query_density - memory_density) * 3.0)
structure_score = 0.15 * alignment

# Graph-boosted scoring [NEW 2026-03]
graph_bonus = min(0.05 * graph_entity_matches, 0.15)  # capped at GRAPH_SCORING_BOOST_CAP

# Staleness penalty (summaries/reflections only) [NEW 2026-03-25]
staleness_penalty = staleness_ratio * 0.15          # base
if staleness_ratio >= 0.8: staleness_penalty *= 2.0  # steep curve
if collection == 'reflections': staleness_penalty *= 0.6
staleness_penalty = min(staleness_penalty, 0.4)     # capped

# Final memory score (live config.yaml weights)
score = (
    0.30 * relevance +
    0.22 * recency +
    0.18 * truth +
    0.05 * importance +
    0.10 * continuity +
    0.10 * topic_match +
    structure_score +          # additive (0.15 * density_alignment), NOT a dict weight
    anchor_bonus +
    graph_bonus +
    penalties            # staleness, size, health-framing, etc.; plus a small timeline/meta bonus for some cases
)  # (memory/memory_scorer.py rank_memories is the source of truth)
```

---

## Knowledge Sources (Prompt Sections)

```python
# Prompt section ordering (formatter.py _assemble_prompt, attention-optimized; a section is omitted when empty;
# _assemble_prompt is the source of truth for render order; budget priority is PRIORITY_ORDER in
# core/prompt/token_manager.py):
[RECENT CONVERSATION]          # 1. Session continuity (1-15 items)
[YOUR STATED FIGURES]          # 1b. Claim-ledger lines of the user's own stated figures (claim_ledger.enabled)
[YOUR DAY COUNTS — dated, already projected to today]  # 1c. Stored dated day counts projected to today (config `day_counts:`, 2026-10-27)
[RELEVANT MEMORIES]            # 2. Semantic hits (1-15 items)
[RECENT SUMMARIES]             # 3. Compressed recent history (1-5)
[SEMANTIC SUMMARIES]           # 4. Query-relevant compressed history (1-5)
[RECENT REFLECTIONS]           # 5. Meta insights, recent (1-5)
[SEMANTIC REFLECTIONS]         # 6. Meta insights, query-relevant (1-5)
[BACKGROUND KNOWLEDGE]         # 7. Wiki snippets (1-3)
[WEB SEARCH RESULTS]           # 8. Real-time web with [WEB_N] source IDs + citation instruction
[RELEVANT INFORMATION]         # 9. Semantic chunks (1-8)
[DREAMS]                       # 10. Synthesis insights (generators are OFF in the shipped config — usually absent; tiers 0/1/2 retired)
[USER'S PERSONAL NOTES]        # 11. Obsidian vault notes; post-filtered by PERSONAL_NOTES_GATE_THRESHOLD (0.60)
[USER UPLOADED ITEMS]          # 12. Persisted user file/image uploads from reference_docs collection
[VISUAL MEMORIES]              # 12b. CLIP-retrieved image memories with captions (entity-gated via extract_graph_entities + intent-proximity disambiguation)
[DAEMON DOCUMENTATION]         # 13. Self-knowledge: architecture docs, PROJECT_SKELETON
[PROJECT COMMIT HISTORY]       # 14. Git commit history (procedural memory)
[ADAPTIVE WORKFLOWS]           # 15. Reusable problem-solving patterns (WHEN/THEN)
[PROPOSED FEATURES]            # 16. Code proposals surfaced for project-related queries
[KNOWLEDGE GRAPH]              # 17. Graph traversal: related entities as natural language
[UNRESOLVED THREADS]           # 18. Open commitments, deadlines, unfinished topics
[UPCOMING SCHEDULE]            # 19. Extracted schedule facts (work, class, exams) [NEW 2026-05]
[GOOGLE CALENDAR]              # 20. Real-time Google Calendar events via OAuth2 [NEW 2026-05]
[RELEVANT EMAILS]              # 20b. Gmail header search results (when the email integration is enabled)
[PROACTIVE INSIGHTS]           # 21. Cross-domain insights from knowledge graph
[USER PROFILE]                 # 22. Categorized facts + anti-confabulation instruction + source excerpts (high-attention zone)
[ACTIVE FEATURES]              # 23. Feature inventory (always present)
[CODEBASE CHANGES SINCE LAST SESSION]  # 24. Git changes (first message only)
[TIME CONTEXT]                 # 25. Current datetime (high-attention zone)
[TEMPORAL GROUNDING]           # 26. Synthesized life context (monthly/weekly/daily notes)
[SHORT-TERM CONTEXT SUMMARY]   # 27. STM analysis + reference_type + temporal_facts + open_threads + constraints
[CURRENT USER QUERY]           # 28. Always last, protected from compression
```

---

## CLI Commands (main.py)

```bash
# Daily Notes - auto-generated conversation summaries
python main.py daily-note                    # Generate for today
python main.py daily-note yesterday          # Generate for yesterday
python main.py daily-note 2026-01-15         # Specific date (YYYY-MM-DD)
python main.py daily-note --force            # Overwrite existing
python main.py daily-note-catchup            # Startup hook (yesterday if missing)
python scripts/daily_note_catchup.py         # Same job, thin entrypoint for the systemd timer (scripts/systemd/)

# Weekly Notes - auto-generated weekly summaries [NEW 2026-01-19]
python main.py weekly-note                   # Generate for current week
python main.py weekly-note 2026-01-12        # Generate for week containing date
python main.py weekly-note --force           # Overwrite existing
python main.py weekly-note-catchup           # Generate last week if missing

# Monthly Notes - auto-generated monthly summaries [NEW 2026-03-10]
python main.py monthly-note                  # Generate for last month
python main.py monthly-note 2026-02          # Generate for specific month (YYYY-MM)
python main.py monthly-note last-month       # Explicit last month
python main.py monthly-note --force          # Overwrite existing
python main.py monthly-note-catchup          # Migrate weekly folders + generate last month
python main.py migrate-monthly               # Just run weekly-to-monthly folder migration

# Narrative Context (Temporal Grounding) [ENHANCED 2026-03-10 - now 3-tier: monthly/weekly/daily]
python main.py refresh-narrative             # Regenerate life state from monthly/weekly/daily notes

# Daemon Documentation (self-knowledge)
# Auto-seeded on GUI startup from the docs listed in config/reference_docs_manifest.txt
# (mtime-based idempotency, skips unchanged files); only manifest docs render as [DAEMON DOCUMENTATION].
# Config: YAML `reference_docs:` (auto_seed, seed_paths) -> REFERENCE_DOCS_AUTO_SEED / REFERENCE_DOCS_SEED_PATHS
python main.py upload-doc <file> [title]     # Upload doc to [DAEMON DOCUMENTATION]
python main.py list-docs                     # List uploaded docs
python main.py delete-doc <title>            # Delete specific doc
python main.py clear-docs                    # Clear all docs

# Obsidian Vault (personal notes)
python main.py embed-vault                   # Index vault to ChromaDB
python main.py embed-vault --force           # Force full re-index
python main.py vault-stats                   # Show indexed chunk count
python main.py clear-vault                   # Clear obsidian_notes collection

# Obsidian Relevance Filtering [NEW 2026-03-20]
# Post-gate threshold: PERSONAL_NOTES_GATE_THRESHOLD=0.60 (YAML: obsidian.gate_threshold)
# Notes below this relevance_score are dropped after multi-stage gating
# Each note header in prompt includes [relevance: X.XX] tag for LLM visibility

# Obsidian Image Support (multimodal models) [NEW 2026-01-30]
# Images (![[image.png]]) in notes are automatically loaded for multimodal models
# Config: OBSIDIAN_INCLUDE_IMAGES=True, OBSIDIAN_MAX_IMAGES_PER_NOTE=3
# Supported: PNG, JPG, GIF, WebP (max 10MB per image, 10MB total per note)
# Image resolution: same folder → parent → attachments → vault root → global search

# Git Memory (procedural knowledge from commit history) [NEW 2026-01-27]
python main.py git-backfill [LIMIT]          # Initial load (default: 200 commits)
python main.py git-update                    # Incremental sync since last backfill
python main.py git-status                    # Show PROCEDURAL collection stats
python main.py git-clear                     # Wipe collection and reset sync state
python main.py git-hot [SINCE_DAYS] [LIMIT]  # Hot files: most-churned in a window (default 90d, top 20) [NEW 2026-07-02]
# Backfilled commits now carry structured diff metadata: change_type + files_changed / lines_added / lines_removed

# Visual Memory [NEW 2026-05]
python scripts/backfill_visual_memory.py     # Re-index existing images into visual_memories + FAISS
python scripts/backfill_visual_memory.py --dry-run  # Preview without writing

# User Profile
python main.py export-profile                # Export to data/user_profile_export.md
python main.py show-profile                  # Print profile to console
```

---

## Daily Notes Generator [ENHANCED 2026-01-22]

```python
# utils/daily_notes_generator.py
class DailyNotesGenerator:
    async def generate_for_date(self, target_date: date, force: bool = False) -> GenerationResult:
        """
        1. Get conversations for date from corpus
        2. Skip if no conversations or note exists (unless force)
           2b. Auto-update: if note exists but conversation count grew by
               >= DAILY_NOTES_UPDATE_MIN_NEW (default 3), regenerate the note
        3. Format conversations for LLM
        4. Calculate active duration (estimated actual usage time)
        5. Calculate intensity (1-10 based on count/active_hours/complexity)
        6. Call LLM with structured prompt (includes Life Events section)
        7. Generate contextual tags using TagGenerator [NEW 2026-01-22]
        8. Build YAML frontmatter + markdown content (with tags)
        9. Atomic write to Obsidian vault
        """

    async def generate_yesterday_if_missing() -> Optional[GenerationResult]:
        """Startup catch-up hook (called by GUI on launch)"""

    # Auto-update helpers:
    def _should_auto_update(target_date: date, current_count: int) -> bool
    def _get_existing_conversation_count(target_date: date) -> int
    def _find_existing_note_path(target_date: date) -> Path | None
    # Config: DAILY_NOTES_UPDATE_MIN_NEW (default 3)

    def _calculate_active_duration(convos: List[Dict]) -> float:
        """
        Estimate actual usage time (not wall-clock span):
        - Reading time: ~200 words/min for responses
        - Typing time: ~40 words/min for queries
        - Gap time: Capped at 30 seconds (idle time excluded)
        Example: 8-hour span might = 1.5 hours active
        """

    def _format_filename(date: date) -> str:
        """Format: 'M D YY Daily Note.md' (e.g., '1 16 26 Daily Note.md')"""

# Note structure:
# - Summary (2-3 sentences from Daemon's perspective)
# - Main Quest: [Primary Focus] (RPG-style framing)
# - Side Quests (other topics)
# - Life Events [NEW]: Work, Study, Sleep, Exercise, Other
#   - "Not discussed today" ≠ "didn't happen"
# - Emotional State (mood tracking)
# - Key Decisions, Knowledge Gained, Open Threads
# - Intensity: X/10

# Frontmatter fields (updated):
# - usage_intensity (was: intensity)
# - span_hours (wall-clock), active_hours (estimated usage)
# - tags: [daily, daemon-generated, coding, productive, ...] [NEW 2026-01-22]

# Scheduling:
# - Cron: 0 2 * * * cd /path/to/daemon && python main.py daily-note yesterday
# - GUI startup: _run_daily_notes_catchup() in launch.py (background thread)
```

---

## Tag Generator [NEW 2026-01-22]

```python
# utils/tag_generator.py
class TagGenerator:
    async def generate_tags(content: str, note_type: str, metadata: dict) -> TagGenerationResult:
        """
        LLM-based tag extraction for Obsidian notes.

        1. Truncate content (max 2000 chars: first 1500 + last 500)
        2. Build prompt with: content, metadata, tag vocabulary
        3. Call LLM (gpt-4o-mini, temp=0.3) for tag extraction
        4. Parse response (handles comma/newline/numbered formats)
        5. Normalize tags (lowercase, hyphenate, remove special chars)
        6. Validate tags (min 2 chars, filter stopwords)
        7. Categorize as known vs custom
        8. Enforce min/max limits (3-10 tags)
        9. Fallback to heuristics if LLM fails
        """

# Tag Vocabulary (100+ tags across 7 categories):
# 1. Life domains (17): work, study, health, exercise, sleep, social, family, ...
# 2. Activities (18): coding, programming, learning, reading, writing, debugging, ...
# 3. Emotions (23): stress, anxiety, happy, motivated, tired, focused, overwhelmed, ...
# 4. Productivity (15): productive, deep-work, flow-state, breakthrough, blocked, ...
# 5. Topics (23): ai, programming, python, math, philosophy, psychology, ...
# 6. Meta (16): crisis, decision, reflection, planning, insight, follow-up, ...
# 7. Events (16): appointment, meeting, interview, presentation, deadline, celebration, ...

# Tag format (Obsidian-compatible):
# - Lowercase with hyphens (e.g., deep-work, mental-health)
# - Quoted in YAML: tags: ["daily", "daemon-generated", "coding", "productive"]

# Integration:
# - DailyNotesGenerator: Analyzes daily note content + metadata
# - WeeklyNotesGenerator: Analyzes weekly summary content
# - Future: .md-based memories with tags as 4th filtering stage
```

---

## Narrative Context (Temporal Grounding) [ENHANCED 2026-03-10]

```python
# memory/memory_consolidator.py
class MemoryConsolidator:
    async def generate_narrative_context(self, recent_weeklies=None, recent_monthlies=None, ...) -> str:
        """
        Synthesize monthly/weekly/daily notes into 'Current Life State' narrative. [3-tier hierarchy]

        Sources (3-tier hierarchy):
        1. Obsidian monthly summaries (<Month YYYY> Summary.md) - 1 max
        2. Obsidian weekly summaries (both monthly-parent and root-level) - 3 max
        3. Obsidian daily notes (both monthly-parent and root-level) - 6 max
        4. Corpus summaries (fallback)

        Output sections:
        - Current Life State (life phase description)
        - Active Threads (ongoing projects/concerns)
        - Emotional Trajectory (mood trend)
        - Recurring Themes (patterns)

        Synthesis prompt includes TEMPORAL ACCURACY RULES:
        - Date attribution derived from daily note frontmatter
        - Multi-day events expressed as date ranges
        - Day-of-week names anchored to actual dates

        Cached to: ./data/narrative_context.txt (0ms retrieval)
        Token budget: Priority 8, 500 token cap
        """

# Update Triggers:
# 1. PRIMARY: Daily note creation → DailyNotesGenerator._trigger_narrative_refresh()
# 2. SECONDARY: After summary consolidation (memory_storage.py)
# 3. FALLBACK: Startup check warns if >24 hours stale
# 4. MANUAL: python main.py refresh-narrative

# Prompt placement:
# [TIME CONTEXT] → [TEMPORAL GROUNDING] → [STM SUMMARY] → [CURRENT USER QUERY]
```

---

## Agentic Search & Tools [NEW 2026-01-22, ENHANCED 2026-03-31]

**Agentic Gate** (`core/agentic/gate.py:evaluate_agentic_gate()`, called from gui/handlers.py) — 4-tier trigger before ReAct loop:
1. **Keyword heuristics** (0ms): computation keywords OR memory keywords ("do you remember", "my notes", etc.) OR web search keywords ("web search", "search for", "search online", "look up") OR tool name keywords ("github", "git stats", "wolfram", "sandbox", "pull request", "open issues", etc. → `needs_tools`) [ENHANCED 2026-05-20]. Explicit search keywords bypass intent veto. Also: URL detection (`http://`/`https://` → agentic mode with `initial_urls` auto-fetch), knowledge keywords (encyclopedic/wiki intent, 4+ word queries), email-by-name patterns, file/saved-document retrieval intent (keywords + regex + pronoun/affirmation continuation; counts as explicit request).
2. **Entity match** (0ms): `extract_graph_entities()` checks query against knowledge graph aliases; known entities (e.g. "Biscuit") trigger memory search
3. **Document generation / self-note intent** (0ms): `detect_document_intent()` / `detect_self_note_intent()`
4. **LLM fallback**: piggybacks on `analyze_for_web_search_llm()` (with a recent-conversation digest for elliptical follow-ups); `needs_memory_search` or `needs_knowledge_search` fields in `WebSearchDecision` catch structural recall/encyclopedic queries. Memory search takes priority: if LLM returns both `should_search` and `needs_memory_search`, the query routes to memory (not web).

Casual skip filter (< 5 words, "thanks", etc.) only applies when no keyword/entity/knowledge/tool-name trigger fired.
`skip_initial_search=True` for computation, memory, knowledge, and tool-name queries. When Tier 1 fires without LLM-generated search terms, initial search is also skipped.

**Post-generation trigger** [NEW 2026-04; OFF by default since 2026-08-28 — `uncertainty_fallback.enabled: false`]: If enabled and the standard response is uncertain ("I don't know"), `UncertaintyDetector` (`core/uncertainty_detector.py`) retries via agentic search. Keyword regex (~18 patterns) + semantic embedding layer. Config: `UNCERTAINTY_FALLBACK_ENABLED`, `UNCERTAINTY_SEMANTIC_THRESHOLD`, `UNCERTAINTY_MAX_LENGTH`.

```python
# core/agentic/controller.py — orchestration, prompt building, model interaction, quality heuristics,
#   nudge retry (re-prompts model when it narrates tools instead of calling them),
#   no-reasoning decision phase (_generate_decision_no_reasoning bypasses chain-of-thought for XML tool emission),
#   tool hints (_detect_tool_hints injects usage hints when query mentions tool names)
# core/agentic/tools.py — ToolExecutor: DISPATCH_TABLE routing (23 rows; 22 offered in the loop — `recall_image` is excluded to save API credits — plus `done_searching`) + the `_dispatch_*` handlers + get_tool_health() (incl. lookup_contact, email_search + email recipient resolution)
# core/agentic/gate.py — 4-tier agentic gate: keyword → entity → tool-name → LLM fallback, email-by-name patterns [NEW 2026-05]
#   Tier 1 also routes file/saved-document RETRIEVAL → tools (FILE_ACCESS_KEYWORDS + regex + pronoun/affirmation continuation); counts as explicit request (bypasses intent veto) [2026-06-08]
#   "Check it out" routing chain [2026-08-22]: FILE_RETRIEVAL_PRONOUN_PATTERN gains check/review/read/inspect/verify/examine/look verbs (+ optional "at", "now" tail; first-person self-reports "I checked it out" excluded); FILE_DOC_CONTEXT_WORDS gains repo/repositor/commit/codebase/docs/pushed; a REQUEST-shaped imperative after prior file/repo context routes to tools with NO pronoun needed ("pull up the veto logic"); _REQUEST_SHAPED_RE tolerates leading ack/discourse markers ("Alright, check it out now", incl. "sure"/"right"); affirmative-directive continuation: ack-opener + request-shaped ≤12 words after a stored-agentic turn continues the agentic session with tools (benzo-turn guard holds — statements aren't request-shaped). Tests: tests/unit/test_pronoun_retrieval_repo.py (10)
# core/agentic/formatters.py — AgenticFormatter: stateless pure formatting methods
# core/actions/ — Internet action executors: telegram.py, discord.py, email.py, google_auth.py, google_calendar.py, google_calendar_create.py, google_calendar_modify.py [NEW 2026-09], google_contacts.py, gmail_search.py, types.py, audit.py, executors.py [NEW 2026-05]
class AgenticSearchController:
    """ReAct loop: Reason → Act (search/compute) → Observe → repeat until done.
    Delegates tool execution to ToolExecutor, formatting to AgenticFormatter."""

    async def run_agentic_search(query: str, system_prompt: str, model_name: str,
                                   initial_search_terms: List[str], initial_context=None,
                                   crisis_level=None, skip_initial_search=False,
                                   initial_urls: List[str] = None, fetch_fastpath=False, gate_modes=None,
                                   forced_action=None, action_query_ws=None,
                                   tool_continuation=None) -> AsyncGenerator[Union[ProgressEvent, str], None]:
        """
        Main loop:
        1. Build prompt with gathered context + tool instructions
        1b. Compute context inventory (summarize RAG-gathered sections) [ENHANCED 2026-03-23]
        1c. Inject [TOOL STATUS] via ToolExecutor.get_tool_health() [NEW 2026-05]
        2. Call LLM for decision (search/wolfram/memory/git_stats/done)
        3. Execute tool if requested (via ToolExecutor), add result to context
        3b. Track memory_search_counts per collection (diversity enforcement) [ENHANCED 2026-03-23]
        4. Repeat until done or max_turns reached
        5. Yield AgenticEvent for each stage (thinking/searching/computed/done)
        6. Final answer: a substantive decision-round answer is REUSED verbatim
           (vetted by _usable_decision_answer(); final synthesis call skipped,
           final_prompt_hash="decision-answer-reuse") — otherwise
           _generate_final_response() streams a fresh full-context synthesis.
           Config: agentic_search.reuse_decision_answer /
           agentic_search.decision_max_tokens (1600, both decision paths) [NEW 2026-07-15]
        """

    # ToolExecutor.get_tool_health() → "[TOOL STATUS]" prompt section [UPDATED 2026-05]
    # Reports per-tool availability: web_search (+ site param), wiki_knowledge (FAISS),
    # memory_search (ChromaDB), wolfram, file_access, git_stats, github, expand_memory, visual_memory,
    # fetch_url, search_stackexchange, search_arxiv, search_pubmed, search_hackernews, email_search,
    # generate_document, create_daemon_note (recall_image reports NOT OFFERED),
    # propose_action (lists calendar_create_event when GOOGLE_CALENDAR_ENABLED).
    # Dedicated API tools are always AVAILABLE (free, no auth).
    # Injected into agentic system prompt + iteration prompts + final prompt.

    # Budget-enforced context accumulation [NEW 2026-03-28]
    def _append_accumulated(session, new_context) -> None:
        """Append to accumulated_context; trims oldest rounds if > context_budget_tokens."""
    # Budget-aware final prompt assembly [NEW 2026-03-28]
    def _build_final_prompt(query, session, initial_context) -> str:
        """Assembles final prompt; trims low-value sections (dreams, reflections, docs,
        summaries) if total exceeds ceiling, preserving recent_conversations + agentic results."""


# core/agentic/types.py
@dataclass
class SearchDecision:
    """LLM's decision at each turn"""
    wants_search: bool = False
    search_query: Optional[str] = None
    search_reason: Optional[str] = None
    wants_wolfram: bool = False         # Computation request
    wolfram_query: Optional[str] = None
    wolfram_reason: Optional[str] = None
    wants_sandbox: bool = False         # Code execution [NEW 2026-01-22]
    sandbox_code: Optional[str] = None
    sandbox_purpose: Optional[str] = None
    wants_memory_search: bool = False   # Memory search [NEW 2026-03-15]
    memory_query: Optional[str] = None
    memory_collection: Optional[str] = None
    wants_memory_expand: bool = False   # Memory expansion [NEW 2026-03-26]
    expand_memory_id: Optional[str] = None
    expand_window: int = 3
    expand_collection: Optional[str] = None
    expand_reason: Optional[str] = None
    wants_git_stats: bool = False       # Git repository stats [NEW 2026-03-29]
    git_stats_query: Optional[str] = None
    git_stats_reason: Optional[str] = None
    wants_recall_image: bool = False   # Visual memory recall [NEW 2026-05]
    recall_image_query: Optional[str] = None
    recall_image_reason: Optional[str] = None
    wants_fetch_url: bool = False      # Fetch URL content [NEW 2026-05]
    fetch_url: Optional[str] = None
    fetch_url_reason: Optional[str] = None
    # Daemon self-note (save working context for future sessions) [NEW 2026-05]
    wants_create_daemon_note: bool = False
    daemon_note_title: Optional[str] = None
    daemon_note_category: Optional[str] = None  # implementation | architecture | research | decisions
    daemon_note_summary: Optional[str] = None
    daemon_note_reason: Optional[str] = None
    # Internet action (propose write action requiring user confirmation) [NEW 2026-05]
    wants_action: bool = False
    action_type: Optional[str] = None  # ActionType value
    action_params: Optional[Dict[str, Any]] = None
    action_summary: Optional[str] = None
    action_reason: Optional[str] = None
    is_done: bool = False
    done_reason: Optional[str] = None
    wants_answer: bool = False
    partial_response: Optional[str] = None


# core/agentic/types.py — Session state [ENHANCED 2026-03-23]
@dataclass
class AgenticSearchSession:
    memory_search_counts: Dict[str, int] = field(default_factory=dict)  # Per-collection diversity tracking
    context_inventory: str = ""  # Summary of what RAG pipeline already gathered
    expand_count: int = 0  # Memory expansion count for session gating [NEW 2026-03-26]
    # ... (also: round_count, search_results, memory_results, etc.)

# MEMORY_SEARCH_TOOL_DEFINITION — Enhanced with per-collection descriptions [ENHANCED 2026-03-23]
# Tool description includes what each collection contains:
#   summaries → profile overviews, biographical questions
#   conversations → temporal recall, specific exchanges
#   facts → individual extracted triples (name=X, age=Y)
#   reflections → session reflections/insights
#   reference_docs → architecture/documentation
#   obsidian_notes → user's personal notes
#   procedural → git commits, how-to knowledge
#   procedural_skills → learned problem-solving patterns
# Diversity enforcement: "avoid searching the same collection repeatedly"

# GIT_STATS_TOOL_DEFINITION — Git repository activity stats [NEW 2026-03-29]
# Function name: "git_stats", single param: query (str, required)
# Natural-language intent parsing → safe git subcommands (log, shortlog, diff, status, etc.)
# [2026-09-02] identity intents: repository_identity (branch+HEAD+tree+status in one
#   round, "repo audit" queries), current_branch, head_identity; explicit repo_path
#   from orchestrator (launch-CWD-independent)

# FETCH_URL_TOOL_DEFINITION — Fetch web page content by URL [NEW 2026-05]
# Function name: "fetch_url", params: url (str, required), reason (str, optional)
# Calls WebSearchManager._tavily_extract([url]); result registered in web_source_map for [WEB_N] citations
# Gated on web_search_manager.is_available(); auto-triggered for URLs in user messages

# PROPOSE_ACTION_TOOL_DEFINITION — Internet write action proposal [NEW 2026-05, ENHANCED 2026-05]
# Function name: "propose_action"
# Params: action_type (enum: send_telegram, send_discord, send_email,
#   github_create_issue, github_comment_pr, calendar_create_event,
#   calendar_update_event, calendar_delete_event [NEW 2026-09: edit/remove an existing
#   event by summary + date or event_id; exactly one match required; update changes in new_* fields]),
#   recipient (str), subject (str), message (str), reason (str),
#   summary (str, calendar only), description (str, calendar only),
#   start_time (str, ISO 8601, calendar only), end_time (str, ISO 8601, calendar only),
#   time_zone (str, IANA, calendar only), calendar_id (str, calendar only),
#   location (str, calendar only)
# Required: action_type, reason (relaxed from action_type, message, reason — calendar uses summary instead of message)
# User sees confirmation prompt and can approve/reject; at most ONE action per turn
# Execution via core/actions/ executors (Telegram, Discord, email, Gmail API, GitHub, Google Calendar)

# core/git_stats_manager.py [NEW 2026-03-29]
class GitStatsManager:
    """Read-only git repository stats for the agentic loop"""

    def is_available() -> bool:
        """True if cwd is inside a git repo"""

    async def execute_query(query: str) -> Dict[str, Any]:
        """Parse natural-language query → safe git subcommand → structured result dict"""

    def format_for_prompt(result: Dict) -> str:
        """Format result dict for LLM context injection"""

# Safety: only ALLOWED_SUBCOMMANDS may execute (log, shortlog, diff, status, branch, etc.)
# Keyword-based intent parsing maps queries to git commands
# Temporal phrase extraction: "this week", "today", "last 30 days" → --since dates

# core/github_manager.py [NEW 2026-05-19]
class GitHubManager:
    """Read-only GitHub API access via gh CLI for the agentic loop"""

    def is_available() -> bool:
        """True if gh CLI is installed and authenticated"""

    async def execute_query(query: str) -> Dict[str, Any]:
        """Parse natural-language query → safe gh subcommand → structured result dict"""

    def format_for_prompt(result: Dict) -> str:
        """Format result dict for LLM context injection"""

# Safety: only read-only gh subcommands (issue list, pr list, run list, release list, etc.)
# Keyword-based intent parsing: issues, PRs, actions, releases, workflows, labels, milestones,
#   contributors, code search
# Config: GITHUB_API_ENABLED, GITHUB_API_TIMEOUT, GITHUB_API_MAX_OUTPUT_LINES, GITHUB_API_REPO
#   YAML section: github_api


# knowledge/wolfram_manager.py [NEW]
class WolframManager:
    """Wolfram Alpha LLM API for computations"""

    async def query(input_text: str) -> WolframResult:
        """
        1. Check cache (MD5 hash key, 1hr TTL)
        2. Check rate limit (token bucket)
        3. Call Wolfram Alpha LLM API
        4. Parse response, cache success
        5. Return WolframResult
        """

    def format_for_prompt(result: WolframResult) -> str:
        """Format result for LLM context injection"""

    def is_available() -> bool:
        """True if WOLFRAM_APP_ID is configured"""


@dataclass
class WolframResult:
    query: str
    success: bool
    result: str = ""
    input_interpreted: str = ""
    assumptions: List[str] = field(default_factory=list)
    error: Optional[str] = None
    execution_time: float = 0.0
    cached: bool = False


# knowledge/sandbox_manager.py [NEW 2026-01-22, UPDATED 2026-05-18]
class SandboxManager:
    """E2B Code Sandbox for secure Python execution"""

    async def execute_code(code: str, use_cache: bool = True, timeout: Optional[int] = None) -> SandboxResult:
        """Execute code in ephemeral sandbox"""

    async def create_session() -> PersistentSession:
        """Create persistent session (variables survive across calls)"""

# Persistent sandbox session [NEW 2026-05-18]:
# Session held on AgenticSearchController._sandbox_session (lazy, 10min timeout)
# Variables/dataframes/imports survive across messages in the same conversation.
# System prompt instructs LLM to reuse existing variables.
# Cleanup: controller.close_sandbox() called in main.py _do_shutdown()

    def format_for_prompt(result: SandboxResult, purpose: Optional[str] = None) -> str:
        """Format result for LLM context injection"""

    def is_available() -> bool:
        """True if E2B_API_KEY is configured"""


@dataclass
class SandboxResult:
    code: str
    success: bool
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    results: List[Dict] = field(default_factory=list)  # Rich outputs (images, etc.)
    execution_time: float = 0.0
    cached: bool = False


# memory/memory_expander.py [NEW 2026-03-26]
class MemoryExpander:
    """Temporal context expansion + summary drill-down for expand_memory tool"""

    def expand(memory_id: str, window: int = 3, collection: str = None) -> dict:
        """
        Two strategies:
        - timestamp_window: fetch ±window chronological neighbors (conversations, reflections, facts, obsidian_notes)
        - source_docs: for summaries, retrieve original conversations via source_doc_ids metadata
          or temporal_anchor_start/end range. Falls back to timestamp_window if no linkage.
        Returns: {anchor_id, collection, expansion_method, turns, total_in_collection, error}
        """

    def clear_cache():
        """Reset cache between ReAct sessions"""


# Protocol handlers (core/agentic/protocols.py) [ENHANCED 2026-05]
# XMLMarkerHandler - for local models: <search>, <fetch_url>, <wolfram>, <python>, <memory>, <expand_memory>, <file_read>, <file_grep>, <file_list>, <get_full_document>, <git_stats>, <github>, <pubmed>, <pattern_scan>, <email_search>, <propose_action>, <lookup_contact>, <done> (see the *_PATTERN constants in core/agentic/protocols.py)
#   Alias patterns: <web_search>/<web_search query="..."> → <search>, <search_memory query="..."> → <memory>
#   Nested XML: <search_memory><query>X</query></search_memory> (DeepSeek-style) via MEMORY_NESTED_PATTERN
#   Nested file/doc/url forms [2026-06-08]: <file_read><path>X</path></file_read> etc. via FILE_*/FETCH_URL/GET_FULL_DOCUMENT _NESTED_PATTERN (+ bare-content path); match attribute-less opening tag only (no double-parse)
#   Helpers: _strip_xml_tags() removes inner tags from content, _extract_nested_tag() extracts child elements
#   Empty args defaulting: git_stats/github/search_memory with empty args fall back to original query
#   Calendar fix: forwards calendar-specific params (summary, start_time, end_time, etc.) to action_params
#   Text parser: only prepends send_ for messaging types (telegram, discord, email), not calendar/github
# NativeToolsHandler - for API models: OpenAI/Anthropic function calling (tool defs gated by github_available param)
#   Text-leak recovery (Pattern 4) [2026-06-08]: no tool_calls (OpenRouter DeepSeek emits call as text) → delegate to XMLMarkerHandler, recover markers so raw XML doesn't leak into the answer
```

### Agentic Config Constants

```python
# config/app_config.py

# Web Search (Tavily)
WEB_SEARCH_ENABLED = True
WEB_SEARCH_API_KEY = os.getenv("TAVILY_API_KEY", "")
WEB_SEARCH_DAILY_CREDIT_LIMIT = 100
WEB_SEARCH_CACHE_TTL_HOURS = 72
# Fixes [2026-03-23]: Tavily 400-char query truncation (web_search_manager.py),
#   long paste prefilter >500 chars skips LLM (web_search_trigger.py:quick_prefilter_should_skip)
# Personal-state guard [2026-08-05]: is_personal_state_statement() — a first-person
#   state statement with no question/lookup shape ("I was taking 900mg... don't want
#   to start it again") never reaches the LLM trigger via the referential-followup
#   bypass (the bare "it" is the user's own situation, not a search target), and
#   teaches adaptive no_search through the deterministic channel.
# Retry-after-inability [2026-08-22]: when conversation context contains the
#   assistant's own search-inability disclosure ("I can't search right now" /
#   "no search results came through") and the query carries a retry cue ("try
#   again", "I fixed it"), search triggers deterministically BEFORE the
#   LLM-first gating (terms = text after the last colon, else the
#   retry-preamble-stripped remainder; source="explicit") — the live retry had
#   hit the 5s LLM trigger timeout and the heuristic fallback said no indicators.
#   Tests: tests/test_web_search_trigger.py::TestRetryAfterInability (5)

# User Location (query localization) [NEW 2026-07-02]
LOCATION_ENABLED = True                 # master switch (YAML section `location`)
LOCATION_IP_LOOKUP_ENABLED = False      # IP geolocation (ipinfo.io → ip-api.com), background-refreshed; shipped location.ip_lookup_enabled: false (opt-in)
LOCATION_IP_CACHE_TTL_HOURS = 6.0
LOCATION_OVERRIDE = ""                  # set in config.local.yaml or DAEMON_USER_LOCATION env
# Chain: override → IP geo (cached, non-blocking) → profile lives_in fact (place-shaped only).
# Consumed by: trigger prompt + decompose prompt (LLM guideline) and
# WebSearchManager._localize_query() backstop ("my area"/"near me" substitution,
# placeless weather queries get location appended). utils/location_resolver.py.
# Scope guard [2026-07-08]: location is for PHYSICAL-SURROUNDINGS queries only.
# Both LLM prompts forbid localizing institution/account/login queries; parsed
# trigger terms + decompose sub-queries pass through
# location_resolver.strip_unjustified_location() (deterministic backstop — drops
# the injected place when the original query has no local cue), and the web-result
# prompt blocks (formatter + agentic controller) carry an institution-identity
# guard (never present a geo-matched institution as the user's own). Regression
# guards for the wrong-college incident.

# Wolfram Alpha [NEW]
WOLFRAM_ENABLED = True
WOLFRAM_APP_ID = os.getenv("WOLFRAM_APP_ID", "")
WOLFRAM_API_URL = "https://www.wolframalpha.com/api/v1/llm-api"
WOLFRAM_TIMEOUT = 30.0
WOLFRAM_CACHE_TTL_SECONDS = 3600
WOLFRAM_RATE_LIMIT_PER_MINUTE = 60
WOLFRAM_MAX_OUTPUT_CHARS = 10000

# E2B Code Sandbox [NEW 2026-01-22]
SANDBOX_ENABLED = True
SANDBOX_API_KEY = os.getenv("E2B_API_KEY", "")
SANDBOX_TIMEOUT_SECONDS = 60
SANDBOX_SESSION_TIMEOUT_MINUTES = 30
SANDBOX_MAX_OUTPUT_CHARS = 4000
SANDBOX_CACHE_TTL_SECONDS = 3600
SANDBOX_RATE_LIMIT_PER_MINUTE = 30

# Git Stats [NEW 2026-03-29]
GIT_STATS_ENABLED = True               # config.yaml git_stats.enabled: true; forced False in DAEMON_MODE=user (the shipped mode)
GIT_STATS_TIMEOUT = 10                 # subprocess timeout (seconds)
GIT_STATS_MAX_OUTPUT_LINES = 50        # cap git command output

# Internet Actions [NEW 2026-05, ENHANCED 2026-05]
INTERNET_ACTIONS_ENABLED = True        # shipped config.yaml internet_actions.enabled: true (code default False); each action type still needs its own credentials + user approval
INTERNET_ACTIONS_TELEGRAM_BOT_TOKEN    # env: TELEGRAM_BOT_TOKEN
INTERNET_ACTIONS_TELEGRAM_CHAT_ID      # env: TELEGRAM_CHAT_ID
INTERNET_ACTIONS_DISCORD_WEBHOOK_URL   # env: DISCORD_WEBHOOK_URL
INTERNET_ACTIONS_SMTP_HOST / _PORT / _USER / _PASSWORD / _FROM
INTERNET_ACTIONS_GITHUB_WRITE_ENABLED = True   # shipped internet_actions.github_write_enabled: true; forced False in DAEMON_MODE=user
INTERNET_ACTIONS_TTL = 300             # action expiry (seconds)
INTERNET_ACTIONS_MAX_PENDING = 5       # max queued actions
INTERNET_ACTIONS_AUDIT_LOG = "logs/actions_audit.jsonl"
# Google OAuth2 + Calendar [NEW 2026-05]
INTERNET_ACTIONS_GOOGLE_CLIENT_ID     # env: GOOGLE_CLIENT_ID
INTERNET_ACTIONS_GOOGLE_CLIENT_SECRET  # env: GOOGLE_CLIENT_SECRET
INTERNET_ACTIONS_GOOGLE_TOKEN_PATH = "data/google_token.json"
GOOGLE_CALENDAR_ENABLED = True         # env: GOOGLE_CALENDAR_ENABLED; shipped config true (needs Google OAuth to do anything)
GOOGLE_CALENDAR_MAX_EVENTS = 10        # max events in prompt
GOOGLE_CALENDAR_LOOKAHEAD_DAYS = 14    # days ahead to fetch (code default 7; shipped internet_actions.google_calendar_lookahead_days: 14)
#   YAML section: internet_actions
```

### Tool Invocation (Prompt Injection)

```python
# Added to system prompt for agentic mode (types.py AGENTIC_SYSTEM_PROMPT_INJECTION).
# 15 numbered tools advertised (recall_image is deliberately NOT advertised —
# excluded from the agentic loop to save vision-API credits):
"""
Available Tools:
1. <search>query</search> - Web search for current events, facts, data
2. <wolfram>query</wolfram> - Computation, math, science, conversions
3. <python purpose="...">code</python> - Execute Python code (numpy, pandas, matplotlib, scipy, sympy, sklearn); variables persist across executions
4. <done/> - Signal task complete
5. <memory collection="...">query</memory> - Search internal memory/knowledge base
6. <file_read path="...">reason</file_read> - Read a file from disk
7. <file_grep pattern="..." glob="*.py">folder</file_grep> - Search file contents
8. <file_list path="..." recursive="false"/> - List directory contents
9. <expand_memory id="..." collection="..." window="3">reason</expand_memory> - Zoom in on a memory
10. <git_stats>query</git_stats> - Git repository activity stats
11. <get_full_document title="...">reason</get_full_document> - Full uploaded doc by exact title
12. <fetch_url url="...">reason</fetch_url> - Fetch web page content by URL
13. <github>query</github> - Read-only GitHub queries (issues, PRs, actions, releases, code search)
14. <email_search query="optional search terms" window_days="7">reason</email_search> - Search the user's email headers
15. <propose_action type="send_email" recipient="..." subject="..." reason="...">body</propose_action> - Propose a write action (user-confirmed)
"""
# Followed by a Tool Selection Guidelines table (task type → best tool), email-by-name
# and fetch_url-vs-search directives, a {max_rounds} tool budget, multi-tool-per-response
# permission, and a Query Reformulation playbook for sparse search results.
```

---

## Insight / Evidence-Assembly Mode **[NEW 2026-08-23]**

```python
# core/insight/ — turn-owning mode PARALLEL to agentic search (theme sweeps / self-assessment)
# types.py       — InsightIntent, FacetQuery/FacetPlan, EvidenceItem, ClaimAssessment, Assessment
#                  (worst-of verdict ordering: disagree > insufficient > partial > agree;
#                  document allowed only on agree/partial)
# detector.py    — deterministic regex: theme-sweep ("gather everything I've said about X"),
#                  personal-theme doc ("...for my therapist" → wants_document=True), explicit
#                  assessment ("check this against what I've told you" / "am I right that...");
#                  detect_insight_statement() feeds the consent offer
# facets.py      — one strict-JSON LLM call → 4-6 facet queries incl. MANDATORY counter-evidence
#                  facet; deterministic fallback
# sweep.py       — UNGATED cross-store sweep (conversations/summaries/reflections/facts/
#                  obsidian_notes/threads via chroma query_collection + corpus_manager.
#                  search_keyword + graph 1-hop w/ hub/stale/appraisal-edge skips + MemoryExpander
#                  around top hits; generous caps replace cosine gating — the per-doc gate can't
#                  pass low-pairwise-similarity/high-collective-signal sets; timeout → partial)
# provenance.py  — stance labels (user-stated / users-own-note / assistant-inferred /
#                  extracted-fact / graph-edge) + "[assistant's interpretation, not your words]"
#                  and "[value judgment — an appraisal, not an objective fact]" markers
# assessor.py    — adversarial strict-JSON assessment; MUST seek refuting evidence; any failure
#                  → "insufficient", never fail-agree
# synthesizer.py — streamed synthesis, hard-coded invariants: quote+date every point, no value
#                  judgments in system voice, mandatory denominator caveat (corpus over-samples
#                  distress days — record-frequency ≠ life-frequency), counter-evidence visible,
#                  MI-shaped close; elevated tone → therapist framing

# Gate (core/agentic/gate.py): insight detection runs BEFORE Tier-3 detect_document_intent
#   (personal-theme docs → insight, not web research); always veto_exempt;
#   AgenticDecision.insight_intent. Consent offer: maybe_arm_insight_offer(query, tone_level)
#   — one-shot slot, max 1/session, non-elevated tone only; handlers inject [INSIGHT OFFER];
#   terse affirmation next turn runs veto-exempt; anything else drops the offer permanently.
# Handler (gui/handlers._run_insight_mode): decompose → sweep (8s keepalive heartbeats) →
#   label → (assess) → stream synthesis → optional doc save via
#   DocumentGenerator.save_prewritten() (prewritten markdown + frontmatter + versioned file +
#   index.json; no research, no LLM, never enters reference_docs);
#   response_mode="insight-assembly"; any exception → fall through to agentic/enhanced.
# memory/corpus_manager.search_keyword(terms, start, end, max_results, context_chars,
#   include_entry) — read-only word-boundary case-insensitive episodic scan; query and
#   response scanned separately for speaker attribution; newest-first; junk-filtered.
#   include_entry=True (2026-08-26) attaches the raw corpus entry per hit — also powers
#   the LIVE-path keyword anchor: memory_retriever.get_memories injects up to
#   KEYWORD_ANCHOR_MAX_HITS=3 exact-match memories when a query proper noun
#   (utils/query_checker.extract_rare_proper_nouns) is absent from the entire semantic
#   pool (KEYWORD_ANCHOR_ENABLED env; obsidian _keyword_search floors proper-noun hits
#   at 0.75; tests/unit/test_keyword_anchor_retrieval.py).
# Config: insight_mode YAML section → INSIGHT_* constants (see Configuration Constants)
# Tests: tests/unit/test_insight_gate.py, test_insight_sweep.py, test_insight_provenance.py,
#   test_insight_assessor.py, test_insight_mode_handler.py, test_corpus_keyword_search.py
```

---

## Personality System (File-Based) **[NEW 2026-03-26]**

```python
# config/app_config.py — Replaces deleted PersonalityManager (JSON configs)
# System prompt = personality text + operating principles, composed via load_personality_text() + load_operating_principles()

def load_personality_text() -> str:
    """Load custom_personality.txt if exists, else default_personality.txt.
    Truncates to PERSONALITY_MAX_CHARS (15000). Returns empty string if no file found."""

def load_default_personality() -> str:
    """Load shipped default personality (for GUI Restore Default button)."""

def load_operating_principles() -> str:
    """Load immutable operating principles (AI limitations, behavioral rules, claim grounding, etc.)."""

# Files:
# config/prompts/default_personality.txt — tone, interaction style, response approach, examples
# <data root>/custom_personality.txt — created by the Personality tab / Settings page Set action (path resolved at call time by get_personality_custom_path(), BC-82; NOT under config/prompts/)
# config/prompts/operating_principles.txt — AI limitations, facts handling, claim grounding,
#   response modes, knowledge source instructions, agentic tool docs, guardrails.
#   2026-08-02: the [USER'S PERSONAL NOTES]/[DAEMON DOCUMENTATION]/[TEMPORAL GROUNDING]
#   guidance blocks (~1.2K tok) moved to core/prompt/section_instructions.py — appended to the
#   system-prompt tail (post-cache-breakpoint) only when the section exists in the turn's context
# Placeholder substitution: {USER_NAME}, {USER_PRONOUNS}, {PRONOUN_SUBJ}, {PRONOUN_OBJ}, {PRONOUN_POSS}

# gui/launch.py — "Personality" tab:
#   Textbox (25 lines) pre-loaded with current personality text
#   "Set" button: saves to custom_personality.txt, enforces PERSONALITY_MAX_CHARS
#   "Restore Default" button: deletes custom file, shows default
#   Operating principles appended automatically, not editable
```

---

## Citation & Provenance System **[NEW 2026-03-26]**

```python
# Every stored interaction includes provenance metadata for audit trail.

# memory/memory_coordinator.py
class MemoryCoordinator:
    @property
    def session_id(self) -> str:
        """Unique session UUID, generated once per MemoryCoordinator instance."""

# memory/memory_storage.py
class MemoryStorage:
    async def store_interaction(query, response, tags=None, session_id=None, provenance=None,
                                user_text=None, ledger_receipt=None) -> Optional[str]:
        """
        Accepts optional provenance dict merged into ChromaDB metadata:
          session_id, response_mode, model_name, thinking_block,
          cited_memory_ids, prompt_hash, agentic_summary
        """

# core/agentic/types.py
@dataclass
class AgenticSearchSession:
    final_prompt_hash: str = ""           # SHA-256 of final assembled prompt
    def get_provenance_summary() -> str:
        """One-line summary: tools used, rounds, searches, memory expansions."""

# core/agentic/controller.py
class AgenticSearchController:
    _last_session: AgenticSearchSession   # Accessible after run_agentic_search()
    # Hashes final prompt (SHA-256), adds [MEM_RECENT_N] / [MEM_SEMANTIC_N] citation markers

# core/response_parser.py
class ResponseParser:
    @staticmethod
    def parse_thinking_block(response) -> Tuple[str, str]:
        """Extract <thinking>...</thinking> and visible answer. Truncated to PROVENANCE_THINKING_MAX_CHARS."""

# gui/handlers.py — Builds the provenance dict per response mode (examples; grep `response_mode` in gui/handlers.py for the full set):
#   agentic:     response_mode="agentic", agentic_summary, prompt_hash, cited_memory_ids
#   enhanced:    response_mode="enhanced"
#   best-of:     response_mode="best-of" (model_name from best-of metadata)
#   best-of-duel: response_mode="best-of-duel", model_name = winner model
#   also: "uncertainty-fallback" (only when that retry is enabled), "insight-assembly", "failed"
#   fallback:    response_mode="fallback"
# Thinking block captured for extended-thinking models (DeepSeek-R1, etc.)

# gui/launch.py — "Provenance" tab (renamed from "Citations")
# Displays per-turn provenance: session_id, response_mode, model, thinking block,
# cited memory IDs, prompt hash, and agentic tool summary.

# Config (app_config.py):
PROVENANCE_ENABLED = True                # Toggle provenance metadata collection
PROVENANCE_THINKING_MAX_CHARS = 4000     # Truncation limit for thinking block storage

# YAML (config.yaml):
# provenance:
#   enabled: true
#   thinking_max_chars: 4000

# gatherer_memory.py fix: recent conversations now build content from Q/A
# when the content field is empty (robustness for older corpus entries).

# Tests: tests/unit/test_provenance.py
```

---

## Knowledge Synthesis Filter Pipeline **[NEW 2026-03-28]**

```python
# knowledge/synthesis_models.py — Data models
class CoherenceLevel(Enum):          # INVALID(0.0), WEAK(0.33), MODERATE(0.66), STRONG(1.0)
class CandidateStatus(Enum):         # PENDING, REJECTED, ACCEPTED, CONVERGING

@dataclass
class SynthesisCandidate:
    concept_a: str                   # First endpoint concept
    concept_b: str                   # Second endpoint concept
    connection_claim: str            # Articulated bridge statement
    walk_path: List[str]             # Full random walk node sequence
    source_domains: Set[str]         # Domain tags crossed
    endpoint_distance: float         # Cosine distance between endpoints
    path_hash: str                   # SHA-256[:16] of walk_path

@dataclass
class SynthesisResult:
    candidate: SynthesisCandidate
    stage_results: List[StageResult] # Per-stage pass/fail/score/timing
    coherence_level: Optional[CoherenceLevel]
    novelty_score_external: float    # 1 - nearest_wiki_similarity
    novelty_score_internal: float    # 1 - nearest_synthesis_similarity
    cooccurrence_similarity: float   # direct cos(A, B) concept similarity (stage-3 known signal)
    template_similarity: float       # how close claim is to generic bridge templates
    composite_score: float
    status: CandidateStatus
    unique_paths: Set[str]           # Convergence: independent walk paths
    unique_sources: Set[str]         # Convergence: distinct concept pairs
    convergence_strength: float      # |paths| * |sources|
    # to_metadata() -> dict, from_metadata(dict, doc) -> SynthesisResult

# memory/synthesis_memory.py — Persistence + convergence tracking
class SynthesisMemory:
    COLLECTION_NAME = "synthesis_results"  # one of the 14 ChromaDB collections
    def __init__(self, chroma_store, similarity_threshold=0.85): ...
    def find_similar(connection_claim, threshold=None, limit=5) -> List[Tuple[SynthesisResult, float]]: ...
    def store_result(result) -> str:       # Deduplicates; updates convergence if similar exists
    def get_recurring(min_paths=3, min_sources=2) -> List[SynthesisResult]: ...
    def get_stats() -> dict:               # {total_insights, converging_insights, collection}
    # Audit queue methods [NEW 2026-04-01]:
    def grade_result(doc_id, grade, notes="", changes_thinking=None, mechanism_real=None, heard_before=None) -> bool:  # Two-layer grading (3 binary screening + 1-5 slider); see `docs/grading_plan.md`
    def get_ungraded(status_filter="", limit=50) -> List[Tuple[str, SynthesisResult]]: ...   # (doc_id, result) pairs
    def get_graded(limit=50) -> List[Tuple[str, SynthesisResult]]: ...
    def get_audit_stats() -> dict:         # {total_graded, valid_count, invalid_count, fp_rate, avg_grade, auto_halt, ungraded_accepted, ungraded_rejected, fp_halt_threshold, min_graded_for_halt}
    def store_rejected_for_audit(result) -> str:  # Stores composite-rejected candidate for FN review

# knowledge/synthesis_filter.py — 7-stage async pipeline (storage is post-pipeline)
# Module-level helpers:
#   _extract_faiss_similarity(results) -> float — extracts top cosine similarity from FAISS search results
#   _compute_template_similarity(claim) -> float — regex-based generic bridge detection
#   _GENERIC_TEMPLATES — compiled regex patterns for vacuous bridge claims
#   _GENERIC_TOKENS — frozenset of generic buzzwords
class SynthesisFilter:
    def __init__(self, chroma_store, model_manager, synthesis_memory=None, graph_memory=None, entity_resolver=None): ...
    async def process_candidate(candidate) -> SynthesisResult:  # Full pipeline, auto-stores accepted
    async def process_batch(candidates) -> dict:
        # Returns: {total, accepted, rejected, rejection_breakdown, accepted_results, avg_stage_times_ms}
        # Also stores composite-rejected candidates for FN audit review via synthesis_memory.store_rejected_for_audit()
    async def _factual_skeptic_pass(result, claim, a, b) -> bool:  # Pass 2 of Stage 5
    @staticmethod
    def _parse_coherence_level(response_text) -> CoherenceLevel:  # Extracted from inline parsing

# Pipeline stages (cheap → expensive):
# 0: text_sanity      — min tokens, verb check, repetition ratio (~0ms)
# 1: domain_crossing   — min 2 distinct domains (~1ms)
# 2: semantic_distance  — endpoint distance in [0.20, 0.90] (~5ms)
# 3: novelty_external   — 3 sub-checks (~15ms, FAISS wiki vector search, 41M vectors):
#      a) claim similarity: full claim vs wiki via FAISS (hard gate at SYNTHESIS_NOVELTY_KNOWN_THRESHOLD=0.88)
#      b) co-occurrence: direct cos(concept_a, concept_b) — known if > 0.45 (replaced
#         the inverted bigram-FAISS "concept_a concept_b" query, 2026-06-27)
#      c) template specificity: regex generic bridge pattern detection
# 4: novelty_internal   — synthesis memory; new paths pass as convergence (~10ms)
# 5: coherence_judge    — two-pass LLM: Pass 1 structural coherence (4-tier rating),
#                          Pass 2 factual skeptic (MODERATE only, binary PASS/FAIL) (~500ms-2s)
# 6: composite_scoring  — weighted 4-signal novelty composite ≥ 0.70 threshold
# Storage happens post-pipeline in process_candidate(), not as a formal stage

# Composite: 0.35*coherence + 0.60*novelty + 0.05*distance + 0.0*structural  (2026-06-30 recalibration)
# Novelty (4-signal):
#   0.25*claim_novelty(1-claim_sim) + 0.30*cooccurrence_novelty(1-cooccurrence_sim)
#   + 0.25*specificity(1-template_sim) + 0.20*internal_novelty(synthesis_memory)

# Config (app_config.py). The synthesis FILTER has no master switch (no SYNTHESIS_ENABLED constant) —
# whether anything runs is decided by the generators, all OFF in the shipped config (paused 2026-07-15;
# Settings toggle): synthesis_pooled / synthesis_generator / synthesis_retrieval / graph_walk `enabled: false`.
SYNTHESIS_MIN_TOKEN_LENGTH = 10
SYNTHESIS_MAX_REPETITION_RATIO = 0.5
SYNTHESIS_MIN_DOMAINS = 2
SYNTHESIS_DISTANCE_MIN = 0.20
SYNTHESIS_DISTANCE_MAX = 0.90
SYNTHESIS_NOVELTY_KNOWN_THRESHOLD = 0.88   # Claim sim gate — only near-verbatim rehashes
SYNTHESIS_NOVELTY_ADJACENT_THRESHOLD = 0.70  # Label threshold
SYNTHESIS_COOCCURRENCE_KNOWN_THRESHOLD = 0.85  # LEGACY bigram gate — retained but UNUSED (inverted; see SYNTHESIS_VALIDATION)
SYNTHESIS_CONCEPT_COSINE_KNOWN_THRESHOLD = 0.45  # ACTIVE stage-3 known gate: direct cos(A,B) > 0.45
SYNTHESIS_MEMORY_SIMILARITY_THRESHOLD = 0.85
SYNTHESIS_COHERENCE_MODEL = "claude-opus-4.8"  # shipped config.yaml synthesis.coherence_model (see the constant for the code default)
SYNTHESIS_COHERENCE_MIN_LEVEL = "MODERATE"
SYNTHESIS_WEIGHT_COHERENCE = 0.35      # 2026-06-30 recalibration (was 0.30)
SYNTHESIS_WEIGHT_NOVELTY = 0.60        # novelty-ranked accept (was 0.40)
SYNTHESIS_WEIGHT_DISTANCE = 0.05       # distance was noise (was 0.15)
SYNTHESIS_WEIGHT_STRUCTURAL = 0.0      # structural const was dead weight (was 0.15)
SYNTHESIS_NOVELTY_W_CLAIM = 0.25             # 4-signal novelty weights
SYNTHESIS_NOVELTY_W_COOCCURRENCE = 0.30
SYNTHESIS_NOVELTY_W_SPECIFICITY = 0.25
SYNTHESIS_NOVELTY_W_INTERNAL = 0.20
SYNTHESIS_COMPOSITE_MIN_SCORE = 0.70   # 2026-06-30 recalibration (was 0.65/0.40)
SYNTHESIS_CONVERGENCE_STRONG_PATHS = 3
SYNTHESIS_CONVERGENCE_STRONG_SOURCES = 2
SYNTHESIS_DEFAULT_BATCH_SIZE = 100
SYNTHESIS_LOG_ALL_REJECTIONS = True

# Audit queue [NEW 2026-04-01]:
SYNTHESIS_AUDIT_ENABLED = True             # shipped synthesis_audit.enabled: true; forced False in DAEMON_MODE=user (the shipped mode)
SYNTHESIS_AUDIT_FP_HALT_THRESHOLD = 0.50   # Auto-halt synthesis if FP rate exceeds this
SYNTHESIS_AUDIT_MIN_GRADED = 10            # Minimum graded results before auto-halt activates

# YAML (config.yaml):
# synthesis:
#   batch_size: 100
#   distance_min: 0.20
#   distance_max: 0.90
#   cooccurrence_known_threshold: 0.85   # 41M-scale recalibrated
#   coherence_model: claude-opus-4.8
#   coherence_min_level: MODERATE
#   weights: {coherence: 0.35, novelty: 0.60, distance: 0.05, structural: 0.0}
#   novelty_weights: {claim: 0.25, cooccurrence: 0.30, specificity: 0.25, internal: 0.20}
#   composite_min_score: 0.70   # 2026-06-30 recalibration

# synthesis_audit:
#   enabled: true
#   fp_halt_threshold: 0.50
#   min_graded: 10
```

---

## Synthesis Generator (Cross-Store Candidate Generation) **[NEW 2026-03-28]**

```python
# knowledge/synthesis_generator.py — Cross-store sampling + LLM bridge articulation
class SynthesisGenerator:
    def __init__(self, chroma_store, model_manager, graph_memory=None, entity_resolver=None): ...
    async def generate_candidates(count=5) -> List[SynthesisCandidate]:
        # 1. Sample personal entities from facts collection (broad query seeds)
        # 2. Sample wiki articles via FAISS semantic_search_with_neighbors (41M vectors)
        # 3. Form cross-domain pairs (deduplicated, domain-classified)
        # 4. Parallel LLM bridge articulation (semaphore-limited concurrency)
        # 5. Package as SynthesisCandidate objects for filter pipeline
    def _sample_personal_entities(n) -> List[Dict]:  # 12 query seeds, shuffled
    def _sample_wiki_articles(n) -> List[Dict]:       # FAISS search, 12 query seeds, shuffled
    def _classify_domain(item) -> str:                # categorize_relation() 5-layer cascade (direct→prefix→token→embedding→LLM)
    async def _articulate_bridge(concept_a, concept_b, domain_a, domain_b, ctx_a, ctx_b) -> Optional[str]:
        # LLM call; returns None on NO_CONNECTION or <5 words
    def _compute_endpoint_distance(concept_a, concept_b) -> float:
        # Graph shortest path (normalized to [0.15, 1.0]) or default 0.55
    def get_sampling_stats() -> dict:                 # {facts_count, wiki_count, graph_nodes, graph_edges}

# Integration:
# - Shutdown: standalone step run_synthesis_dreaming() (driven by main.py, own SYNTHESIS_DREAM_TIMEOUT_S) — when SYNTHESIS_POOLED_ENABLED,
#   PooledConceptSynthesisGenerator is the SOLE generator; the retired Tier 0/1/2
#   personal->wiki path (retrieval, graph walk, cross-store) only runs if pooled is off
# - Pipeline: generate_candidates() → SynthesisFilter.process_batch() → SynthesisMemory
# - On acceptance: provisional bridge edge created (weight=0.0, status="provisional")
# - Graph sparsity guard: skips if graph < SYNTHESIS_GENERATOR_MIN_GRAPH_NODES nodes

# Config (app_config.py):
SYNTHESIS_GENERATOR_ENABLED = False               # Tier 2 RETIRED (config.yaml enabled: false)
SYNTHESIS_GENERATOR_CANDIDATES_PER_SESSION = 5
SYNTHESIS_GENERATOR_LLM_CONCURRENCY = 5
SYNTHESIS_GENERATOR_MIN_GRAPH_NODES = 20

# YAML (config.yaml):
# synthesis_generator:
#   enabled: false                                  # Tier 2 RETIRED
#   candidates_per_session: 5
#   llm_concurrency: 5
#   min_graph_nodes: 20

# Tests: tests/unit/test_synthesis_generator.py; calibration: tests/test_synthesis_calibration.py
# Fixtures: tests/fixtures/calibration_candidates.json
```

---

## Retrieval-Based Synthesis Generator **[NEW 2026-04-01]**

```python
# knowledge/synthesis_retriever.py — Structural query extraction + FAISS search + adversarial eval
class RetrievalSynthesisGenerator:
    def __init__(self, chroma_store, model_manager, graph_memory=None, entity_resolver=None): ...
    async def generate_candidates(count=5) -> List[SynthesisCandidate]:
        # 1. Sample personal facts from ChromaDB
        # 2. LLM structural query extraction (few-shot): fact → structural pattern query
        # 3. FAISS semantic search (41M vectors) using structural query
        # 4. Adversarial evaluation: LLM judges structural vs surface connection
        # 5. Package as SynthesisCandidate objects
    # Same interface as SynthesisGenerator — drop-in replacement

# Config (app_config.py):
SYNTHESIS_RETRIEVAL_ENABLED = False                  # Tier 0 RETIRED (pooled generator replaced it)
SYNTHESIS_STRUCTURAL_QUERY_MAX_TOKENS = 100          # Max tokens for structural query LLM call
SYNTHESIS_RETRIEVAL_K = 5                            # FAISS results per structural query
SYNTHESIS_RETRIEVAL_MIN_SIMILARITY = 0.25            # Min cosine similarity for FAISS results
SYNTHESIS_BRIDGE_ON_ACCEPT = True                    # Create provisional graph edge on acceptance
SYNTHESIS_BRIDGE_RELATION = "structural_parallel"    # Relation type for provisional bridges

# Graph walk generator config (app_config.py):
GRAPH_WALK_HUB_DEGREE_THRESHOLD = 15   # Hub dampening: log-scale penalty above this degree
GRAPH_WALK_MIN_DOMAINS = 2             # Min distinct domain categories per walk

# YAML (config.yaml):
# synthesis_retrieval:
#   enabled: false                                  # Tier 0 RETIRED
#   structural_query_max_tokens: 100
#   retrieval_k: 5
#   min_similarity: 0.25
#   bridge_on_accept: true
#   bridge_relation: structural_parallel
```

---

## Visual Memory **[NEW 2026-05]**

```python
# knowledge/clip_manager.py — OpenCLIP (VISUAL_MEMORY_CLIP_MODEL + _PRETRAINED) singleton via get_clip_manager(), lazy-loaded
class CLIPManager:
    """Singleton CLIP model for image/text embedding (512-dim vectors).
    Lazy-loaded on first use — no GPU/model overhead until needed."""

    def encode_image(self, image) -> Optional[np.ndarray]:
        """Preprocess an already-loaded image object, return 512-dim L2-normalized CLIP embedding (None on failure)."""

    def encode_image_from_path(self, path: str) -> Optional[np.ndarray]:
        """Load an image file, then encode_image()."""

    def encode_text(self, text: str) -> Optional[np.ndarray]:
        """Tokenize text, return 512-dim L2-normalized CLIP embedding (None on failure)."""


# knowledge/visual_memory_store.py — Dual storage: ChromaDB + FAISS FlatIP
class VisualMemoryStore:
    """Dual-index storage: ChromaDB 'visual_memories' collection (text metadata, captions)
    + FAISS FlatIP index (CLIP 512-dim vectors). SHA-256 content dedup on ingestion."""

    def add_image(self, image_path, clip_embedding, caption, source="upload", entity_ids=None,
                  media_type="image/png", image_hash="") -> Optional[str]:
        """Store image: FAISS vector + ChromaDB doc. Returns doc_id. Dedup by SHA-256 (has_hash())."""

    def search_by_clip(self, query_embedding, k=5) -> List[Dict]:
        """FAISS inner-product search on CLIP vectors → top K image results."""

    def search_by_text(self, query, k=5) -> List[Dict]:
        """ChromaDB semantic search on captions/metadata."""


# knowledge/visual_memory_pipeline.py — Ingestion pipeline
class VisualMemoryPipeline:
    """Ingestion: CLIP embed → vision LLM caption → entity tag → store."""

    async def ingest_image(self, image_path, source="upload", context_text="", media_type="") -> Optional[str]:
        """Full pipeline: CLIP encode → vision LLM caption → entity extraction → dual store."""


# knowledge/visual_retrieval.py — Hybrid retrieval for prompt injection
class VisualRetriever:
    """Hybrid retrieval: CLIP text→image similarity + ChromaDB text search.
    Entity hard-filtering via target_entities parameter.
    Returns results in note_images format for prompt builder."""

    async def retrieve_visual_memories(self, query, k=5, max_images=3, target_entities=None) -> Dict[str, Any]:
        """Hybrid search: CLIP text embedding vs stored image embeddings + ChromaDB caption search.
        Merges and deduplicates results. When target_entities provided, hard-filters
        to images tagged with at least one target entity (falls back to all on empty).
        Returns note_images-compatible format."""


# Entity-gated retrieval (gatherer_knowledge.py:get_visual_memories):
#   A. Filter junk caption artifacts from stored entity IDs (_VISUAL_JUNK_IDS)
#   B. Entity resolution via extract_graph_entities() (alias-aware)
#   C. Substring fallback for visual-only entities not in graph
#   D. Multi-entity disambiguation via intent-proximity (_VISUAL_INTENT_WORDS)
#   E. Pass target_entities to VisualRetriever for hard-filtering
# Short messages (<=5 words) without intent override suppress retrieval.
# Prompt instruction: do not mention images unless user explicitly asks.

# Integration:
# - Collection: 'visual_memories' in ChromaDB (14 total collections)
# - Prompt section: [VISUAL MEMORIES] (after [USER UPLOADED ITEMS])
# - Agentic tool: recall_image exists in DISPATCH_TABLE but is NOT offered in the loop (excluded to save API credits); visual memories arrive via context
# - Backfill: scripts/backfill_visual_memory.py — re-index existing images

# Config (app_config.py):
VISUAL_MEMORY_ENABLED = True             # live config.yaml enabled: true (app_config default False)
VISUAL_MEMORY_CLIP_MODEL = "ViT-B-32-quickgelu"   # OpenCLIP model variant (+ VISUAL_MEMORY_CLIP_PRETRAINED)
VISUAL_MEMORY_MAX_IMAGES = 3            # Max images per query (max_images_prompt)
VISUAL_MEMORY_CAPTION_MODEL = "gpt-4o-mini"  # Vision LLM for captions
VISUAL_MEMORY_INDEX_PATH = "data/clip_index.faiss"   # CLIP FAISS index
VISUAL_MEMORY_META_PATH = "data/clip_metadata.json"  # FAISS-side metadata
# SHA-256 content dedup is pipeline-level (no config flag)

# Tests (tests/unit/):
# test_clip_manager.py — CLIPManager singleton, encode_image, encode_text
# test_visual_memory_store.py — dual storage, dedup, FAISS/ChromaDB search
# test_visual_memory_pipeline.py, test_visual_memory_gating.py, test_visual_retrieval_off_loop.py — ingestion, entity gate, retrieval
```

---

## Google OAuth2 + Calendar Integration **[NEW 2026-05]**

```python
# core/actions/google_auth.py — OAuth2 credential management
class GoogleAuthManager:
    """Manages Google OAuth2 credentials for Gmail and Calendar APIs.
    Handles installed-app OAuth2 flow, token persistence, automatic refresh,
    and scope-upgrade detection."""

    def __init__(self, client_id="", client_secret="", token_path="data/google_token.json", scopes=None): ...
    @property is_configured -> bool:      # client_id and client_secret set
    @property is_authenticated -> bool:
        """True if a valid (or refreshable) token exists."""
    def get_credentials(self):
        """Return valid credentials or None (refreshes if expired)."""
    def has_scope(self, scope_url: str) -> bool:
        """Check if current token has a specific OAuth scope."""
    def needs_scope_upgrade(self) -> bool: ...
    async def authenticate(self, port: int = 0) -> bool:
        """Run browser-based OAuth consent flow (local redirect). Persists token to disk; True on success."""

def get_google_auth() -> GoogleAuthManager | None:
    """Lazy singleton from config. Returns None if client_id/secret unconfigured."""

# Scopes: gmail.send, gmail.readonly, calendar.readonly, calendar.events,
#         contacts.readonly, contacts.other.readonly
# One-time auth: scripts/reauth_google.py (re-runs consent + backs up the old token)


# core/actions/google_calendar.py — Read-only calendar fetch
async def fetch_upcoming_events(max_events=10, lookahead_days=7) -> List[Dict]:
    """Fetch upcoming events from Google Calendar API. 5-min cache.
    Returns: [{summary, start, end, all_day, location}, ...].
    Silent [] on disabled/unconfigured/error."""

def clear_cache() -> None:
    """Reset module-level event cache."""


# core/actions/google_calendar_create.py — Calendar event creation (write action)
# core/actions/google_calendar_modify.py — Update/delete existing events (write actions; exact-single-match resolution, wall-clock times) [NEW 2026-09]
async def create_calendar_event(proposal: ActionProposal) -> ActionResult:
    """Create a Google Calendar event via Calendar API POST.
    Requires calendar.events scope. Expects proposal.params:
    summary (str), start_time (str, ISO 8601), end_time (str, ISO 8601),
    description (optional), calendar_id (optional, default "primary"),
    time_zone (optional, default "America/Chicago"), location (optional)."""


# core/actions/email.py — Gmail API primary, SMTP fallback, contact resolution [ENHANCED 2026-05-28]
async def send_email(proposal: ActionProposal) -> ActionResult:
    """Gmail API first → SMTP fallback only if Gmail unconfigured.
    No SMTP fallback after Gmail API attempt (prevents duplicate sends).
    Resolves recipient names to emails via _resolve_recipient() if no '@'."""
async def _resolve_recipient(name: str) -> tuple:
    """Resolve name → email via google_contacts.resolve_contact(). Single match auto-resolves."""
async def _try_gmail_send(proposal, recipient, message) -> ActionResult | None:
    """Returns ActionResult on attempt, None if Gmail not configured."""
async def _smtp_send(proposal, recipient, message) -> ActionResult:
    """SMTP fallback path."""


# core/actions/google_contacts.py — People API contact search [NEW 2026-05-28]
async def search_contacts(query, max_results=10) -> List[Dict]:
    """Search saved Google Contacts by name. Returns [{name, email, source="contacts"}]."""
async def search_other_contacts(query, max_results=10) -> List[Dict]:
    """Search 'Other Contacts' (auto-saved). Returns [{name, email, source="other_contacts"}]."""
async def resolve_contact(name, max_results=10) -> List[Dict]:
    """Combined: saved → other → Gmail header fallback. Deduped by email."""
def clear_cache() -> None:
    """Clear the contacts cache."""

# core/actions/gmail_search.py — Gmail header search fallback [NEW 2026-05-28]
async def search_gmail_contacts(query, max_results=10) -> List[Dict]:
    """Search Gmail From/To headers for email addresses matching a name.
    Returns [{name, email, direction, source="gmail_headers"}].
    Concurrency-limited (_MAX_CONCURRENT_FETCHES=5), own-email filtered."""


# core/actions/executors.py — Executor wiring [REFACTOR 2026-05-31]
# ActionExecutorRegistry.execute() now routes via core/actions/registry.py ACTION_SPECS
# (spec.resolve_executor()), replacing the hand-wired per-type _execute_* methods.
# Adding an action = one ACTION_SPECS entry + its executor module. See registry section below.


# Prompt sections (formatter.py):
# [UPCOMING SCHEDULE] — extracted schedule facts (work, class, exams) from fact_extractor
# [GOOGLE CALENDAR]   — real-time events from Google Calendar API via OAuth2

# Gatherer (gatherer_knowledge.py):
# get_google_calendar_events(max_events=10) — async wrapper around fetch_upcoming_events()

# Eval sections: eval/section_registry.py carries a row per prompt section (upcoming_schedule, google_calendar, ...)

# Config (app_config.py):
INTERNET_ACTIONS_GOOGLE_CLIENT_ID      # env: GOOGLE_CLIENT_ID
INTERNET_ACTIONS_GOOGLE_CLIENT_SECRET   # env: GOOGLE_CLIENT_SECRET
INTERNET_ACTIONS_GOOGLE_TOKEN_PATH = "data/google_token.json"
GOOGLE_CALENDAR_ENABLED = True          # env: GOOGLE_CALENDAR_ENABLED; shipped internet_actions.google_calendar_enabled: true
GOOGLE_CALENDAR_MAX_EVENTS = 10
GOOGLE_CALENDAR_LOOKAHEAD_DAYS = 14     # code default 7; shipped internet_actions.google_calendar_lookahead_days: 14
GOOGLE_CONTACTS_ENABLED = True          # env: GOOGLE_CONTACTS_ENABLED
GOOGLE_OTHER_CONTACTS_ENABLED = True    # env: GOOGLE_OTHER_CONTACTS_ENABLED
GOOGLE_GMAIL_SEARCH_ENABLED = True      # env: GOOGLE_GMAIL_SEARCH_ENABLED

# Tests: tests/unit/test_google_auth.py, test_google_calendar.py, test_calendar_create.py,
#        test_calendar_prompt.py, test_gmail_send.py, test_google_contacts.py
```

---

## Backup B2 Upload **[NEW 2026-05]**

```bash
# scripts/backup_data.sh — Enhanced with Backblaze B2 cloud upload
# After local encrypted backup, uploads to B2 via rclone:
#   rclone copy "$BACKUP_FILE" "b2-daemon-crypt:backups/" --progress
# Prunes remote backups older than KEEP_DAYS:
#   rclone delete "b2-daemon-crypt:backups/" --min-age "${KEEP_DAYS}d"
# Requires: rclone configured with b2-daemon-crypt remote
```

---

## Retrieval Quality Benchmarks **[NEW 2026-02-17]**

```bash
# Run benchmarks (real embeddings, ~5s)
pytest tests/benchmarks/ -m benchmark -v

# Exclude benchmarks from regular test runs
pytest -m "not benchmark"
```

```python
# tests/benchmarks/ — Two suites: synth (seeded fixtures) + real (cases sampled from production ChromaDB)
# conftest.py: session-scoped ChromaDB + CorpusManager + MockTimeManager fixtures;
#   real_benchmark_config, real_seeded_stores, real_retrieval_env for real-data suite
# retrieval_benchmark.py: BenchmarkResult + RetrievalBenchmark harness (recall@K, MRR)
#   Content-hash identity matching (_content_hash, _normalize_content)
#   Per-collection retrieval routing via retrieval_method field
# test_retrieval_quality.py: parametrized pytest cases + structural validation
#   TestRealDataRetrievalQuality + TestRealDataStructure test classes [NEW 2026-05-16]
# report_generator.py: markdown report grouped by intent type
# tests/fixtures/retrieval_benchmarks.yaml: synth seed memories + test case definitions
# data/benchmarks_private/retrieval_benchmarks_real.yaml: local real-data cases [NEW 2026-05-16]

# scripts/sample_real_benchmark.py — Sample real data from production ChromaDB [NEW 2026-05-16]
# scripts/benchmark_retrieval.py — Full benchmark runner [NEW 2026-05]
# Metrics: Recall@1/3/10, MRR (aggregate + per-intent), Precision@10,
#   intent classification accuracy, per-component retrieval latency (p50/p90/p95),
#   cold vs warm embedding latency, full prompt build latency
# History: data/benchmark_history.json (append-only, tracks runs over time)
# Docs: docs/BENCHMARK_METRICS.md (metric definitions + interpretation guide)
# Usage: python scripts/benchmark_retrieval.py

# Current scores: see docs/METRICS_SNAPSHOT.md (regenerated) /
#   docs/BENCHMARK_METRICS.md for current retrieval-benchmark numbers.
```

---

## Prompt Caching (OpenRouter) **[NEW 2026-06-26]**

```python
# models/model_manager.py — system prompt split into cached prefix + uncached tail
#
# orchestrator._build_system_prompt() inserts PROMPT_CACHE_BREAKPOINT after the
# stable base (personality + principles + identity). _format_messages_with_cache()
# partitions on it:
#   system: [ {text: <stable base>, cache_control: ephemeral},   # cached across turns
#             {text: <per-turn tail: topic/threads/tone/plan>} ] # uncached
# Per-turn churn no longer invalidates the cached prefix.
#
# _strip_cache_breakpoint(text)  → removes the marker on EVERY non-cache path
#   (non-cacheable models, image requests, tools, fallback, agentic direct-create).
#   Any NEW code that builds a system message directly MUST call it.
#
# Observability: all API paths send OpenRouter usage accounting and log usage:
#   extra_body={"usage": {"include": True}}          # OpenRouter reports cache stats
#   stream_options={"include_usage": True}           # streaming usage chunk
#   _log_cache_usage(usage, model_name=, where=)     # → [PromptCache] line

# Verify caching is actually working:
#   grep '\[PromptCache\]' daemon_debug*.log
#   → [PromptCache] HIT|WRITE|MISS model=… where=… cache_read=… cache_write=… cache_discount=…
```

- **HIT** = served from cache (cheap). **WRITE** = wrote to cache this turn (~1.25x).
  **MISS** = no cache activity.
- `supports_prompt_caching()` gates `cache_control` to **Anthropic / recent GPT** models.
  The active model is user-selected via config.yaml `models.active` (changed
  frequently — e.g. deepseek-v4, kimi-3); prompt-caching behavior depends on whichever
  model is active. Server-side auto-cachers (DeepSeek, Kimi) get no `cache_control`;
  explicit caching only fires when the active model is an Anthropic / recent-GPT one.
- Anthropic minimum cacheable prefix is **1024–4096 tokens** (model-dependent); a
  smaller stable base silently won't cache (`cache_read=0` on repeats).

---

## Quick Debug Commands

```bash
# Run full unit suite (either works — root conftest.py adds project to sys.path)
python -m pytest tests/unit/ -q
venv/bin/pytest tests/unit/ -q

# Check coverage
python -m pytest --cov=. --cov-report=term

# Run single test file
python -m pytest tests/unit/test_memory_coordinator_methods.py -v

# Check corpus size
wc -c data/corpus_v4.json

# View recent conversations (shape of the corpus file: see memory/corpus_manager.py)
python -c "import json; d=json.load(open('data/corpus_v4.json')); print(type(d), len(d))"

# Check ChromaDB collections
python -c "import chromadb; client = chromadb.PersistentClient('./data/chroma_db_v4'); print([c.name for c in client.list_collections()])"

# Test prompt builder
# (UnifiedPromptBuilder needs wired dependencies — use scripts/profile_memories_task.py or the eval harness instead of a bare constructor)
```

---

**End of Quick Reference**

**Last updated**: 2026-10-27

This document provides instant lookup for critical functions and patterns.

---

## Registry-Driven Write Actions + `github_write` [2026-05-31]

<!-- registry-driven write actions + github_write [2026-05-31] -->

```python
# core/actions/registry.py — ACTION_SPECS: single source of truth per write action
@dataclass(frozen=True)
class ActionSpec:
    action_type: ActionType
    executor_ref: str          # "module:function" — resolved lazily at call time
    required: Tuple[str, ...]
    optional: Tuple[str, ...] = ()
    batch_param: Optional[str] = None       # optional list of required-field dicts (e.g. calendar events[])
    intent_patterns: Tuple[str, ...] = ()   # explicit-action (forced) detection
    backfill: Optional[Callable[[str], Dict[str, str]]] = None
    health: str = ""           # tool-health line
    field_hint: str = ""       # required-field directive for forced rounds
    enabled_flag: Optional[str] = None       # extra app_config gate
    summary: Optional[Callable[[dict], str]] = None
    accepts_check: Optional[Callable[[dict], bool]] = None   # extra shape rule beyond required fields
    def resolve_executor(self) -> Callable: ...   # lazy import of executor_ref

is_action_enabled(spec) -> bool
enabled_action_types() -> Tuple[ActionType, ...]
detect_action_intent(query) -> Optional[ActionType]   # explicit write-action intent
backfill_params(action_type, query) -> Dict[str, str] # deterministic field fill
# Specs: github_create_issue, github_comment_pr, send_email, send_telegram, send_discord,
#        calendar_create_event, calendar_update_event, calendar_delete_event
# build_forced_tool_schema(action_type) -> one-value-enum tool schema for a forced round

# core/actions/github_write.py — GitHub writes via gh CLI (human-gated)
WRITE_ALLOWLIST = frozenset({("issue", "create"), ("pr", "comment")})
async def create_github_issue(proposal) -> ActionResult   # gh issue create --title/--body
async def comment_github_pr(proposal) -> ActionResult     # gh pr comment <n> --body
# Gated on INTERNET_ACTIONS_GITHUB_WRITE_ENABLED + gh auth; failures -> failed ActionResult.

# core/agentic/tools.py — DISPATCH_TABLE: the ONE decision->handler routing table.
# Both ToolExecutor.dispatch_single AND controller._dispatch_single_inner iterate it
# (after reroute_url_search()), so the two routers can never drift.
# (23 DISPATCH_TABLE rows; 22 offered in the loop, `recall_image` excluded).

# core/actions/executors.py — ActionExecutorRegistry.execute() routes via ACTION_SPECS:
spec = ACTION_SPECS.get(proposal.action_type)
return await spec.resolve_executor()(proposal)

# models/model_manager.py
async def generate_once(self, prompt, model_name=None, system_prompt="You are a concise and helpful assistant.", max_tokens=256,
                        temperature=None, top_p=None, disable_reasoning=False)
# generate_async(..., disable_reasoning=True) / generate_once(..., disable_reasoning=True):
#   suppress native reasoning separation to force the answer into visible content
#   (used internally by reasoning-only recovery; not a normal-call knob). [NEW 2026-06]
#   native reasoning is also suppressed automatically w/ tools.
# Tool capability: MODEL_CAPABILITIES / the supports_* classifiers in models/model_manager.py (see the capability-registry notes above).
# _classify_api_error [2026-08-21]: [CREDITS EXHAUSTED] classification added for
#   HTTP 402 / "requires more credits" (OpenRouter payment errors).
# Streaming API-error fail-fast [2026-08-21]: gui/handlers checks the
#   accumulated stream head (first <=5 chunks) against API_ERROR_PREFIXES —
#   an error-sentinel head aborts the stream display and shows the friendly
#   module-level _API_ERROR_DISPLAY template instead (raw OpenRouter HTTP-402
#   JSON was streamed verbatim to the user 3x on 08-18); same guard on the
#   agentic path. Tests: tests/unit/test_api_error_fail_fast.py

# memory/memory_consolidator.py — single extractive path (mid-session + shutdown)
EXTRACTIVE_SUMMARY_PROMPT                  # one copy of the extractive prompt
class ConsolidatedSummary(BaseModel): ...  # content/timestamp/tags/importance_score
async def consolidate_memories(self, memories) -> Optional[ConsolidatedSummary]
# <=2 slices pass through extractively (no LLM); empty -> None. shutdown_processor delegates here.

# memory/claim_tracker.py — cascade reads metadata via store.get_by_id() (real method),
# skips missing docs, swallows resolver failures, skips headers/bullets/short lines.
```

Config: `config.yaml internet_actions.github_write_enabled: true`. Tests:
`test_github_write.py`, `test_tool_wiring_parity.py`, `test_process_user_query.py`.
