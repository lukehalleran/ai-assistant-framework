# Bug-class catalog

A permanent register of the MECHANISMS behind the defects found in this project,
not a list of bugs. Every class carries: what the mechanism is, where it has
struck, how to find further instances WITHOUT reading the whole project, what
structural closure exists, and an honest status. It is the reference an audit
starts from and the place a fix ends: naming the class is part of shipping.

Started 2026-09-10 from the whole audit record (2026-07-14 → 2026-09-10:
`docs/archive/BUG_RETROSPECTIVE_20260715_20260904.md` §3's fifteen classes; the
independent audits `docs/audits/AUDIT_SWEEP_20260831.md`, `docs/audits/AUDIT_SWEEP_20260903_CODEX.md`,
`docs/archive/INDEPENDENT_AUDIT_20260905.md`, `docs/archive/AUDIT_20260906_CONVERSATION.md`,
`docs/HANDOFF_20260909_independent_bug_audit.md`; the generalization,
situation-coverage and claim-support audits; `CLAUDE_CHANGELOG.md`'s 46
batches; and the 2026-09-10 doc-drift audit). Four read-only extraction passes
produced ~90 candidate blocks; duplicates were merged here by mechanism.

## How to use and maintain this file

- **Every fix names its class.** The commit body and the changelog line carry
  `class: BC-nn` (several if it is several). A fix whose mechanism matches no
  entry ADDS one — that is the point where the catalog grows.
- **Every audit starts here.** An audit runs the detectors of the classes in
  scope (§ Detection methods) before free reading; new findings are filed
  under an existing class or a new one. Handoffs carry a `CLASS` line
  (`docs/DEVELOPMENT_WORKFLOW.md` §5).
- **A class entry is five lines**: Mechanism · Incidents (dated, file, one
  line, source) · Find (a runnable method or a named guard; `(proposed)` when
  untested) · Closure (named module/test/doctrine, or "per-incident") ·
  Status (`closed` = a structural guard fails on recurrence · `partial` =
  doctrine or chokepoint exists but adoption is manual · `recurs` = fixed
  per-incident only · `open` = no closure).
- **Status is downgraded, never argued up.** A class marked `closed` that
  strikes again becomes `partial` with the new incident and the reason the
  guard missed it.
- **IDs are stable.** Never renumber; retire by marking `merged into BC-nn`.
- The retrospective (`docs/BUG_RETROSPECTIVE_*`) is the narrative; this file is
  the index. `CLAUDE.md` links here; it does not repeat entries.

## Index

| ID | Class | Family | Status |
|---|---|---|---|
| BC-01 | Bare-substring keyword matching | A matching | partial |
| BC-02 | Negation-blind trigger matching | A | partial |
| BC-03 | Proximity regex crosses a sentence boundary | A | partial |
| BC-04 | Classifier missing an anchor or qualifier | A | partial |
| BC-05 | Short-circuit skips the only component that could judge the shape | A | partial |
| BC-06 | Agentic gate over-fire on non-requests | A | recurs |
| BC-07 | Probabilistic verdict overrides a deterministic route | A | closed |
| BC-08 | Continuity/topic misread on fragments and greetings | A | recurs |
| BC-09 | Classification on the merged attachment blob | A | partial |
| BC-10 | Dead wiring: consumer reads what no producer sets | B wiring | partial |
| BC-11 | Live setting never reaches an already-built consumer | B | partial |
| BC-12 | Config key never reaches its runtime reader | B | partial |
| BC-13 | Feature flag gates one path, not its siblings | B | partial |
| BC-14 | Call-signature kwarg mismatch (dead call) | B | recurs |
| BC-15 | Protocol/schema vocabulary drift (taught ≠ parsed; enum gap) | B | partial |
| BC-16 | Related constants drift / one constant, two purposes | B | partial |
| BC-17 | Sentinel/prefix registered in one list, not all | B | partial |
| BC-18 | Newest-first list consumed as oldest-first | C ordering/shape | closed |
| BC-19 | List position treated as priority; parallel arrays assumed aligned | C | partial |
| BC-20 | Writer/reader shape mismatch swallowed to an empty result | C | partial |
| BC-21 | Compare or coerce on the serialized form | C | partial |
| BC-22 | Budget write-back corrupts a typed or keyed section | C | partial |
| BC-23 | Metered key ≠ rendered key | C | closed |
| BC-24 | Floors and top-ups re-admit ungated or unbudgeted content | C | partial |
| BC-25 | Downstream consumer blind to gathered evidence | C | recurs |
| BC-26 | Duplicate "canonical" write or render paths | C | partial |
| BC-27 | Fallback path omits a check the primary enforces | C | partial |
| BC-28 | Derived-signal feedback latch | D state | partial |
| BC-29 | Self-teaching store poisoned by a non-independent signal | D | recurs |
| BC-30 | State scoped to the wrong lifetime | D | partial |
| BC-31 | Read-through cache not invalidated by the mutation path | D | partial |
| BC-32 | Cache-key inconsistency between call sites | D | partial |
| BC-33 | Non-transactional multi-step write | D | closed |
| BC-34 | Undo built on replace semantics against a merge-only store | D | closed |
| BC-35 | Non-atomic or colliding store writes | D | closed |
| BC-36 | Corrupt or wrong-shape store loaded as empty state | D | partial |
| BC-37 | Processes fighting over shared state (script/test vs daemon) | D | partial |
| BC-38 | Check-then-act race | D | partial |
| BC-39 | Lock guards construction, not initialization | D | closed |
| BC-40 | Cancellation does not reach thread-pool work | D | open |
| BC-41 | Eager expensive acquisition blocking the turn | D | partial |
| BC-42 | Shared mutable object returned by reference | D | closed |
| BC-43 | Liveness recorded only at operation end | D | partial |
| BC-44 | Model/stream artifacts leaking to display or storage | E model output | recurs |
| BC-45 | Shown ≠ stored ≠ recorded | E | partial |
| BC-46 | Prompt instruction loses to a structural input or model prior | E | recurs |
| BC-47 | Failure or not-run collapsed into a valid empty result | E | partial |
| BC-48 | Confabulated action-completion claim | E | partial |
| BC-49 | Mid-loop narration shipped as the answer | E | partial |
| BC-50 | Verifier's own false corrections | E | partial |
| BC-51 | Attribute or count inferred from a label, not the user's words | E | recurs |
| BC-52 | Lossy multi-hop derivation; stale claim resurfaces unrevalidated | E | partial |
| BC-53 | Speaker attribution lost across merge, clip or extraction | E | closed |
| BC-54 | Fact provenance failure (unsupported span) | F extraction | recurs |
| BC-55 | Junk-object admission | F | recurs |
| BC-56 | Polarity inversion | F | partial |
| BC-57 | LLM sentinel string treated as literal data | F | closed |
| BC-58 | Guard covers only the first-observed path | G coverage | recurs |
| BC-59 | Owner-identity hardcoding | G | partial |
| BC-60 | Corpus-calibrated constants shipped as universal | G | open |
| BC-61 | Owner-domain-scoped vocabulary lists | G | partial |
| BC-62 | Tests that cannot fail | H tests/tooling | closed |
| BC-63 | Validation not against the deployed function | H | recurs |
| BC-64 | Fixture or fake contract drift | H | partial |
| BC-65 | Git-state-dependent tests | H | closed |
| BC-66 | Exclusion/ignore lists drift from their justification | H | partial |
| BC-67 | Resource cap miscalibrated against the selected workload | H | open |
| BC-68 | Undefined names without a lint floor | H | closed |
| BC-69 | Silent ops failures (exit-0 jobs, dead backups) | H | partial |
| BC-70 | Log, comment or severity misdescribes the control flow | H | partial |
| BC-71 | Documentation and tool self-description drift | H | partial |
| BC-72 | Unobservable decision (no receipt in telemetry or debug) | H | partial |
| BC-73 | Ambiguous short-form token expanded to an unstated referent via background context | E | partial |
| BC-74 | Broad continuation/affirmation arm outranks a narrower explicit-request arm | A | partial |
| BC-75 | Self-authored artifact laundered into evidence via a persistent store | E | open |
| BC-76 | Closure by phrase-append (narrow remedy pattern) | J process | open |
| BC-77 | Autonomy guardrail vetoes an explicit user request; dispatcher receipt still claims success | B | partial |
| BC-78 | Exhausted budget enforced only at the leaf call; routing and self-description still promise the capability | B | partial |
| BC-80 | Long operation's outcome delivered only on the request that started it | E | partial |
| BC-81 | Private instance of a process-wide heavyweight resource | D | partial |
| BC-82 | Change validated only under the committed default configuration | G | open |
| BC-83 | Sandbox or probe resolves live code or live paths through the inherited environment | H | open |
| BC-84 | One invalid element discards a whole multi-item verdict | E | partial |
| BC-85 | Verbatim-span contract with a paraphrasing model | E | partial |
| BC-86 | Undocumented function-body import (load-bearing placement indistinguishable from an accident) | B | partial |
| BC-87 | gather(return_exceptions=True) results admit BaseException into typed code | D | partial |
| BC-88 | Setting read straight from the environment, outside the config pipeline | B | partial |
| BC-89 | Small-budget structured LLM call on a reasoning-capable model | E | partial |
| BC-90 | Per-route request-shape constraint lives outside the capability registry | B | partial |
| BC-91 | Machinery text treated as content by a downstream consumer | E | partial |
| BC-92 | Separator discarded at a split and re-guessed at the join | E | closed |
| BC-93 | Empty-iterable reduction | D | partial |
| BC-94 | Wall-clock test fixture crosses a calendar boundary | H | partial |
| BC-95 | Positional index used as durable identity in a mutable collection | D | partial |
| BC-96 | Production time consumed as content time | C | partial |
| BC-97 | Non-specific provenance annotation | E | partial |
| BC-98 | State flag set on one copy of a dual-stored record | D | partial |
| BC-99 | Priority admission lets one unbounded section starve the rest | C | partial |
| BC-100 | Content-relative time words read as now-relative | C | partial |
| BC-101 | Absolute wall-time bound in a test on shared hardware | H | partial |
| BC-102 | Floating transitive dependencies on a fresh install | H tests/tooling | partial |
| BC-103 | Model left to compute a quantity the code already knows | C | partial |
| BC-104 | Date used as an artifact's identifier | H tests/tooling/docs/git | partial |
| BC-105 | Probe traffic visible through an unfiltered reader | G coverage | closed |

## A. Matching and routing (deterministic classifiers)

### BC-01 Bare-substring keyword matching
- Mechanism: a keyword list is matched by plain substring against lowered text, so the keyword fires inside an unrelated longer word or enum string.
- Incidents: 2026-07-21 `"crisis"` ⊂ `str(CrisisLevel.CONVERSATIONAL)` floored every session (found 08-27); 2026-08-28 `'solve'` ⊂ "resolution"; 2026-08-29 `'how'` ⊂ "shower" (13 s loop); 2026-09-01 `'actions'` ⊂ "not taking any actions" (152 s loop); 2026-09-08 `"ice"` ⊂ "Price" armed the distress floor on homework turns (RETRO §3.1; CHANGELOG 08-28, 08-29, 09-08); 2026-09-12 the CHOKEPOINT ITSELF was bounded on the LEFT only (deliberately, so 'solve' kept matching "solves"), so every keyword still fired inside any longer word it prefixes: `'numb'` ⊂ "number"/"numbers" (567 corpus hits) and `'down'` ⊂ "downloaded"/"download" (154) set a 13,343-char statistics-homework paste to `harm_score: 4.0 (0H, 0M, 2C)` → CONCERN, which armed the distress-sticky floor across the session (39 of 163 turns that day, nine of them R-package-install debugging answered under LIGHT SUPPORT); `'dead'` ⊂ "deadline"/"deadlift" (177) and `'war'` ⊂ "warning"/"warm"/"warehouses" (105) left 17 corpus rows stored `is_heavy_topic=True` with no valid heavy hit at all (10 of them ordinary prose, 7 on 09-11). The same batch's FIRST cut then over-generated in the other direction — an altered stem matched alone, so `'hate'` ⊂ "hat" and a gcc banner "(Red Hat 14.3.1-4)" in an R install log scored a HEAVY hit — caught by DM-30 before shipping. Eleven incidents in the window.; 2026-10-28 topic labeller `utils/topic_manager.py` chopped a trailing "s" from any candidate ("in the news" → "In The New", which named a thread) — replaced by spaCy POS: plural head nouns lemmatized, leading function words dropped
- Find: DM-01 — `rg -n "\bin (query|text|q|msg)_?lower\b|\bin \w+\.lower\(\)" --type py` and confirm each hit routes through `utils/trigger_match.py`; enum checks must compare `.value` membership, never `str(enum)`. DM-30 for the chokepoint's own boundary rule, in BOTH directions.
- Closure: CM-01 chokepoint `utils/trigger_match.py` adopted at gate keyword lists, action intents, email arms, visual gate, web-search phrases, `query_checker.heavy_keyword_hits`, the four harm-score scans; since 2026-09-12 a bare word matches itself or a sense-preserving inflection and nothing else (both boundaries; e-drop / consonant-doubling / c→ck handled, and an altered stem requires its suffix), a list that genuinely wants prefix semantics declares it with a trailing `*` (`discriminat*`, `remind*`), and `trigger_match.prefix_only_hits` is the migration predicate that lets read-time checks neutralize flags already persisted under the old rule; `tests/unit/test_trigger_match.py`, `tests/unit/test_web_search_trigger_keyword_boundary_budget.py`.
- Status: partial — `dm01_raw_substring` has gated a new raw `in` test since 2026-09-11, and the boundary rule is now bidirectional and measured (DM-30), but the rule is still a hand-written morphology approximation (no stemmer/lexicon) and nothing statically forces a NEW keyword list through the chokepoint in the first place.

### BC-02 Negation-blind trigger matching
- Mechanism: a cue fires without checking a nearby negation ("don't search", "I did not take").
- Incidents: 2026-08-18 vent-shape test stripped stance markers but not negation, teaching 7 `no_search` exemplars; 2026-09-04 nine sites (web search, action detection, visual gate, file retrieval, email arms) ignored negation entirely; 2026-09-06 `fact_source` supported `took=5mg` from "I did not take <medication> today" (CHANGELOG 08-18, 09-04 item 8, 09-06).
- Find: DM-01 — any deterministic trigger site not calling `trigger_match.is_negated`/`has_non_negated_hit`; `fact_source._clause_is_negated` for extraction.
- Closure: `utils/trigger_match.NEGATION_CUE_RE` + 5-token window (09-04); clause-scoped negation in `memory/fact_source.py` (09-06). Deliberately NOT applied to `_ACTION_DISAVOWAL_RE`/probabilistic adders (documented).
- Status: partial — each new domain needed its own adoption.

### BC-03 Proximity regex crosses a sentence boundary
- Mechanism: a `.{0,N}` window meant to bound two cues spans `? . !`, so an unrelated clause satisfies the pattern.
- Incidents: 2026-09-08 `core/insight/detector._IMPLICIT_PERSONAL_COMPARISON_RE` routed a t-distribution question into 32 s of pattern analysis + PubMed (HANDOFF_20260908 F4). 2026-09-27 `core/intent_classifier` temporal-adverb rule used a whole-message DOTALL lookahead: "agi last year super low. … I would say?" → temporal_recall@0.85 (a `?` in a later sentence licensed an adverb in an earlier one); now a sentence-scoped predicate. Unfixed siblings: `core/insight/detector._RECORD_ESTABLISHES_RE`, `_PERSONAL_PLUS_EXTERNAL_RE` (FOLLOWUPS).
- Find: `rg -n '\.\{0,[0-9]+\}' --type py` then check the window excludes `[^.?!\n]`.
- Closure: per-site rewrite to `[^.?!\n]{0,N}`.
- Status: partial — one site fixed; no lint.

### BC-04 Classifier missing an anchor or qualifier
- Mechanism: a keyword/regex router lacks a required anchor (possessive, personal-record cue, request shape, TitleCase), so it over- or under-fires.
- Incidents: 2026-08-27 unanchored "can you"/`document` rode file-continuation into a 106 s loop; 2026-08-31 `pattern_temporal` had no personal-record anchor (AUDIT 08-31 F3); 2026-09-05 `requires_fresh_public_evidence` under-fired on second-person wrappers and over-fired on pronoun-less private questions (FABLE_HANDOFF 09-05); 2026-09-08 `_REQUEST_SHAPED_RE` matched `read` the R function (HANDOFF_20260908 N1); 2026-09-10 calendar-create matched the user's narration "I only put professors hours in calendar" because the detector lacked a request/self-narration anchor (calendar forced-action handoff T9); 2026-09-12 `query_checker._is_heavy_topic_heuristic` returned True for ANY message over 2,500 chars — a length PROXY for "pasted news article" standing in, unqualified, for the thing it proxies: an 18,549-char R package-install log with zero heavy-keyword hits was stored `is_heavy_topic=True` on length alone and armed the distress-sticky floor over the nine debugging turns that followed; 2026-09-12 (evening) the card/calendar claim grammar behind NO_CARD_NOTICE and the "not on your calendar" notice had no voice or referent anchor — a pronoun THING plus a particle STATE matched "wake up to", "given up", "all there is to it", and `approve it` matched a news summary's "whether Congress would need to approve it" (8 of the 15 stored notice replies spurious, the annotator marking the same sentences `[unverified action claim]`); the same evening `institution_resolver`'s bare cross-domain cues ("withdrawal", "registration", "enrollment", "transcript") made "benzodiazepine withdrawal symptoms" and "voter registration deadline" school logistics and prefixed the owner's school to both searches; 2026-09-12 (follow-up review F1) the calendar family's anchor was any calendar-thing word, never WHOSE calendar — "The event is already scheduled for March." was a claim and, with one unrelated event gathered, drew "I don't see that on your calendar" (the handler's title/weekday match compares a claim to events; it does not attribute it) — and a reporting frame vetoed a whole sentence, dropping the independent owner claim in "The email says the meeting is already scheduled, and it is already on your calendar for Friday at 3 PM."; 2026-09-21 the card-claim REFERENT-ANCHOR listed queue/pending as "never ordinary vocabulary" while "queued" is also the grammar's STATE slot: the matched word anchored itself and the check could not fail ("it's still queued up", said of a PR rundown, drew NO_CARD_NOTICE). Hard/soft anchors; a soft-only claim needs action context (0278d90).
- Post-push 2026-09-12: self-report trimming zeroed git retrieval even when commits were the report's subject. `repository_context.is_repository_status_report` shares categorized repository cues and commit-record noun syntax between the trim and gatherer; all other personal-context caps still apply. Clean/wrapped outcome fixtures: `tests/unit/test_sep12_repository_status_context.py` (now `test_context_gatherer_repository_status.py`); 2026-10-08 temporal_recall's bare `used to` matched "the variance you are used to" in a homework paste (anchored to `(i|we) [adverb] used to`, PR #48 — grammatical shape, CM categorized-generic); `classify_claim_time` habit cues missed a spread weekday schedule with no "every" (first-person present verb + spread weekday list → habit, the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: DM-09 — adversarial probe set against the deployed function (`scripts/probe_tone_backstop.py` pattern), with the live texts as fixtures.
- Closure: per-detector anchors (`_entity_mention_is_proper` TitleCase doctrine, head-anchored request shapes, `is_personal_doc_search`, private-sphere token sets, `_match_is_self_narration`); 2026-09-12 `action_claim_guard._claim_sentence_eligible` — VOICE (a categorized reporting-frame table + an owner-directed `approve` check) and REFERENT ANCHOR (an approval-surface word in the same or immediately preceding sentence; the ambiguous "proposal" only beside a first/second-person reference) — shared by `claims_pending_card`, `claims_calendar_state` and `annotate_unverified_action_claim`, and `institution_resolver`'s three cue tables (school-logistics / cross-domain / school-domain anchor). Tests: `test_action_claim_guard_eligibility.py`, `test_institution_resolver_identity_scope.py`.
- Status: partial — no standing adversarial-probe suite across detectors.

### BC-05 Short-circuit skips the only component that could judge the shape
- Mechanism: a conservative deterministic rule plus a "confident no" short-circuit means a whole message shape is never judged by anything — the cheap stage says "nothing here" and the expensive judge is skipped on exactly that verdict.
- Incidents: 2026-09-10 "The president says he will pay everyone 5000…" scored heuristic 0.0/no keywords → the LLM trigger was skipped, `requires_fresh_public_evidence` needs question+temporal cues a share lacks; 2026-09-09 "Uhm. Please investigate thank you" same skip, no context consult (HANDOFF_20260910_web_search_gap); 2026-09-10 (evening) "jot down a note for this session: TA sessions are Saturdays at 11 CT" scored gate "no trigger" though `create_daemon_note` exists — the deterministic tiers' conservative "no" left the note-save shape unjudged by any component, and the reply confabulated a queued calendar event instead (probe-dump handoff T5); 2026-10-08 the builder's web trigger paid a ~3 s LLM call before applying its own deterministic active-suppression veto, which then discarded the answer (veto now runs first for non-pattern candidates, matching the function's other skip paths — the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: for every `if conf <= 0 and not hits: return` style short-circuit, enumerate which shapes reach 0.0 (a probe set of statement-shaped inputs) and whether any later stage sees them.
- Closure: `consult_classifier` flag + `public_actor_statement` arm + contextual `is_verification_request`, pinned by `test_web_search_trigger_search_gap.py` (09-10); `query_checker.is_note_save_request` + a gate Tier-1 tools arm for the note-save shape (probe-dump A3).
- Status: partial — the public-claim, verification and note-save shapes are closed; other zero-signal short-circuits still require shape enumeration.

### BC-06 Agentic gate over-fire on non-requests
- Mechanism: a gate tier classifies conversation as tool-worthy and launches a multi-second to multi-minute loop for no informational need.
- Incidents: 2026-07-15 60 s on a vibe remark (continuation override); 2026-08-18 49 s via `temporal_recall@0.85`; 2026-08-27 106 s paste, 369 s decision timeout with zero tools; 2026-08-29 151 s on lyrics; 2026-09-02 129 s on an emotional check-in, cause invisible until `gate_reason` was surfaced (RETRO §3.12); 2026-09-10 course-document narration forced a calendar-create loop that invented a 17:00 event (calendar forced-action handoff T9); 2026-09-10 (evening) a forced calendar-create round on an explicit recurring-event request still burned 7.8 s of web search + 3.6 s of wiki lookup inside the agentic loop with no informational need (probe-dump handoff T6/probe 2). 2026-10-14 a vent + pasted homework progress report ran the computation loop (36 s, decision round chose "answer" with no tool) because 'integral' appeared mid-paste; only the file arm had head/tail scoping (BC-58).
- Find: DM-10 — `jq -r 'select(.mode=="agentic-search") | .gate_reason' logs/turn_records.jsonl | sort | uniq -c` against `wall_elapsed_s` outliers; the 09-04 audit found `llm-fallback` launched 27 % of agentic turns.
- Closure: per-arm (word caps, head anchors, vent-shape veto, action arm, decision-timeout one-shot); `gate_reason` in every record. 2026-10-14: `_tier1_keyword_hit` is the one Tier-1 keyword hit test (code-strip + negation + head/tail scope), gated by DM-44.
- Status: recurs — no precision measurement of the Tier-4 LLM fallback; the web/wiki legs of a forced action round are still unguarded (see BC-58 sibling incident, same handoff).

### BC-07 Probabilistic verdict overrides a deterministic route
- Mechanism: an LLM flag early-returns and discards a routing decision already computed deterministically, or is accepted without a speech-act check.
- Incidents: 2026-08-31 `needs_pattern_analysis` early-returned `modes=["insight"]` (AUDIT 08-31 F7); 2026-09-06 pattern flag accepted on a self-report (AUDIT 09-06 item 1).
- Find: `if <llm_verdict>: return` after a deterministic result variable is assigned in the same function.
- Closure: preemption stands down when a deterministic route exists; `detector.allows_pattern_classification` speech-act gate.
- Status: closed for the two sites; no repo-wide check.

### BC-08 Continuity/topic misread on fragments and greetings
- Mechanism: topic/thread/STM scores a fragment, pronoun continuation or greeting in isolation and asserts a shift or a restatement.
- Incidents: 2026-07-28 "It was maybe 3 years…" → "Exercise Routine"; 2026-08-22 a two-word riff → "Tactical Gear" with an invented question; 2026-09-03 "Hey" after 13 h rendered as message #3 of the old topic; 2026-09-05 previous heavy flag carried onto a fresh session (RETRO §3.13; CHANGELOG 09-03, 09-05).
- Find: any topic-shift/thread site not using the shared `query_checker.topics_related` / `is_anaphoric_continuation` / `is_fragment_continuation` / `is_greeting_opener`.
- Closure: those shared predicates; `orchestrator._thread_context_is_stale`; `stm_skip_shape`.
- Status: recurs — every new terse shape needs its own detector; no "resolve against the previous exchange by default" architecture.

### BC-09 Classification on the merged attachment blob
- Mechanism: intent/tone/topic/STM/keyword scoring reads user text + full attachment content, so words inside a pasted transcript drive routing.
- Incidents: 2026-09-04 `temporal_recall@0.85` from "history/timeline" inside lecture transcripts (18 turns + 8 summaries pulled); a 2024 note scored 1.00 against a 130 K-token merged query; 2026-09-06 `_keyword_search` scored 0.9 on `'' in query` for single-chunk uploads (CHANGELOG 09-04, 09-06).; 2026-10-14 an INLINE paste (no attachment): "I feel terrible … wasted my time" + 1,500 chars of math scored CONVERSATIONAL 0.19 in one semantic embedding.; 2026-10-28 the inverse shape: "make a clean version of this" with an attached PDF inherited the previous turn's topic via the plain-text anaphora rule — `_extract_topics(has_attachment=)` fresh-classifies attachment turns
- Find: each classifier call site receives `ctx.user_text`/`analysis_text`, never `merged_input`/`processed_query`; `ANALYSIS_QUERY_MAX_CHARS` is the fix signature.
- Closure: enhanced mode passes raw text; Stage 3 does the one merge; `tests/unit/test_file_processor_attachment_turn.py`. 2026-10-14: `utils/paste_shape.authored_head` — on a paste-sized message the semantic tone score also reads the user's own head before the structural paste boundary and takes the more elevated score (never lowers, no extra LLM call, no teaching).
- Status: partial.

## B. Wiring and configuration

### BC-10 Dead wiring: consumer reads what no producer sets
- Mechanism: a key, field or flag is read that nothing emits (or a value is computed and never forwarded), so the intended behaviour silently never runs.
- Incidents: `distance` key never emitted → `semantic_score` zero for every doc until 2026-07-14; `.intent_type` None until the 07-03 alias; `EscalationTracker` updated only on the unused `process_user_query` path (08-18); `.trigger` vs `tone_trigger` (08-27); query-rewrite `model=` kwarg raised on every call since 2026-01-23 (09-04); `daemon_self_notes` fetched and discarded (INDEPENDENT 09-05 F2). Sixteen incidents — the largest class (RETRO §3.2); 2026-10-08 `main._gather_session_state` read `conversation_logger.buffer` (twice), an attribute no class defines — `hasattr` hid it (removed, the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: DM-02 registry parity tests; DM-16 config-key reachability; DM-19 kwarg grep; a WARNING log that repeats every turn is itself a signal (N1 was found that way).
- Closure: CM-02 parity tests for the four registries (`test_tool_wiring_parity`, `test_model_capability_wiring`, `test_budget_meters_rendered_sections`, API-error prefix parity); `POST_RESPONSE_HOOKS` single registry.
- Status: partial — recurs for any knob outside a registry.

### BC-11 Live setting never reaches an already-built consumer
- Mechanism: a setter updates config and reports success, but a frozen `from`-import, an `__init__`-copied attribute, a lazily-built singleton or a cache keeps the old value.
- Incidents: 2026-09-09 `gatherer_web` frozen `WEB_SEARCH_ENABLED`; `WebSearchRateLimiter.daily_limit`; `ContextPipeline._enable_query_rewrite`; calendar read cache after update/delete (HANDOFF_20260909 F04/F06/F10). 2026-09-12 `analyze_for_web_search_llm` declared `web_search_enabled: bool = True`, so the agentic gate (which passes nothing) classified as if web search were ON regardless of the live Settings toggle — the same F04 shape one call layer further out, found by the DM-31 scanner written for BC-78 and closed with `_resolve_web_search_enabled`.
- Find: DM-04 — same-instance before/after probe (construct once, exercise, call the setter, reuse the SAME instance); grep module-level `from config.app_config import X` in modules a setter targets.
- Closure: CM-06 call-time reads (import doctrine case 3) + setters walk live instances; `tests/unit/test_settings_core_live_controls.py`.
- Status: partial — each new setting needs the probe.

### BC-12 Config key never reaches its runtime reader
- Mechanism: a YAML key is validated by schema but read under another name, or never threaded into the constructor.
- Incidents: 2026-09-01 `google_calendar_lookahead_days` never passed; 2026-09-04 `features.rewrite_timeout_s: 0` never reached `ContextPipeline`; `PROMPT_TOKEN_BUDGET_DEFAULT` dead for API models until 07-25 (CHANGELOG 09-01, 09-04; CLAUDE.md Key Config). 2026-09-12 `web_search.daily_credit_limit` reached its enforcement point (`WebSearchRateLimiter`) but no ROUTING reader: the trigger took the budget as a parameter default, so the config value could not influence the decision to search at all (DM-31, closed with `live_remaining_credits()`).
- Find: DM-16 — for each YAML leaf, count readers outside `schema.py`/`app_config.py`; 0 or constant-only = candidate.
- Closure: per-incident (`_build_context_pipeline_config()` factored).
- Status: partial.

### BC-13 Feature flag gates one path, not its siblings
- Mechanism: a kill switch is read by one implementing surface only.
- Incidents: 2026-08-31 `PATTERN_ANALYSIS_ENABLED` gated the agentic tool but not the insight facet (AUDIT 08-31 F17, found by two auditors). 2026-09-21 the no-card backstop had no expected-to-act gate while the external-claim correction ten lines above it did; `hooks/pre-push` pass 1 had no Daemon gate while pass 3 did, and changed non-unit tests rode pass 1.
- Find: `rg -n "<FLAG>"` across the tree; every path whose docstring names the feature must read it.
- Closure: flag reaches both paths.
- Status: partial (one instance).

### BC-14 Call-signature kwarg mismatch (dead call)
- Mechanism: a caller passes `model=` where the signature is `model_name=` (or duplicates a kwarg inside `**kwargs`); the `TypeError` is swallowed by a fallback.
- Incidents: query rewrite dead 2026-01-23 → 09-04; `summarizer.generate_async` stray kwarg (09-04); `generate_async` local branches "multiple values for model_name" (09-06 referee).
- Find: DM-19 — `rg -n "generate_(once|async|with_openai)\(" --type py | rg "model="`; drive call sites through a kwargs-capturing fake client (`tests/unit/test_forced_top_p.py` pattern).
- Closure: per-incident.
- Status: recurs (three instances in eight months).

### BC-15 Protocol/schema vocabulary drift (taught ≠ parsed; enum gap)
- Mechanism: the vocabulary the model is taught and the vocabulary the parser or schema accepts diverge; a forced round has no valid expression and substitutes a sibling type.
- Incidents: 2026-08-29 fixed attribute groups couldn't express calendar fields; 2026-09-01 `ACTION_ATTR_RE` truncated at an apostrophe (F20); 2026-09-09 `PROPOSE_ACTION_TOOL_DEFINITION` enum lacked update/delete → a forced delete emitted a create (F12); 2026-09-10 action detectors missed the system's own "queue it up" / "approval card pop up" wording and recurrence amendments, leaving affirmative and retry turns unrouteable; 2026-09-10 (evening) a note-save request found no expressible route in the action-type vocabulary (only a bare tool, `create_daemon_note`, existed, with nothing bridging "jot down a note" phrasing to it) — the reply disclaimed the capability outright rather than routing to the tool (probe-dump handoff T5, sibling of the same turn's BC-05 incident); 2026-09-10 round 3 retest — `claims_pending_card`/`claims_calendar_state` still lacked the modal/participle vocabulary the assistant's OWN retry offers actually use ("the card should be up now", "it's already in place", "re-queued"), and `is_offer_affirmation`/`is_action_retry_request`/`is_clarification_answer` all returned False on "Yes it failed" — a five-way vocabulary gap between what the system says/asks and what its own parsers recognize, all on the SAME turn; 2026-09-20 `DocumentGenerator` had only ONE deliverable type ("analysis"/report) — a rewrite/derivative request ("write a new document using info in attachment and applied formatting fixes") had no expressible route and was silently coerced into the sibling type it did have, producing a cited research report ABOUT a resume the user wanted rewritten, until `classify_deliverable`/`compose_from_material` gave the vocabulary its missing second member (`gui/handlers._run_doc_generation`, round 2). 2026-10-25 Tier-4 had no file outcome (the 09-27 email outcome was its only sibling): a request to pull a document whose noun was misspelled missed Tier 1's lexical file arm and ran tool-less; `needs_file_search`/`file_query` + `tier4_llm_files` added (class also BC-27, BC-46).
- Find: diff `ACTION_SPECS`/`ActionType` against every tool-schema enum and every taught tag in `core/agentic/types.py` vs what `protocols.py` matches; replay the assistant's own offer/completion phrasings through the detectors; DM-02 `test_tool_wiring_parity`.
- Closure: registry-driven attribute parsing; `build_forced_tool_schema` one-value enum; `resolve_forced_action` coerce-or-reject; forced-type and assistant-self-phrasing parity tests in the 09-09/09-10 regression modules; `query_checker.is_note_save_request` bridges the note-save phrasing to the `create_daemon_note` tool (probe-dump A3); round 3 widens `claims_pending_card`/`claims_calendar_state` with the modal/participle forms (A13) and adds `is_failure_report` ("yes it failed", "didn't go through"…) to the affirmation family so a bare failure report after a retry offer routes to a forced retry (A12).
- Status: partial — forced action types, current self-phrasing, and the note-save bridge are guarded, but vocabulary families can still drift outside those registries; round 3 closed the specific five phrasings found, not the class.

### BC-16 Related constants drift / one constant, two purposes
- Mechanism: two constants encode one relationship (collect 6000, truncate 3500) or one constant serves two features.
- Incidents: 2026-08-31 `_SOURCE_MATERIAL_TRUNC` vs the 6000-char collector (F23); `GOOGLE_CALENDAR_MAX_EVENTS` as fetch limit AND batch cap (F35). 2026-09-19 one env NAME read with two literal defaults: `GATE_COSINE_THRESHOLD` 0.45 in a dead `context_gatherer` constant vs gate_system's live 0.50, and `REFLECTIONS_ON_DEMAND` on in the summarizer vs off in its only caller (pinned by `tests/unit/test_env_default_single_source.py`; 12 more names in the env-read inventory); 2026-10-08 `relation_classifier.MULTI_VALUED_RELATIONS` declared medications/conditions/foods plural but only cross-dedup consumed it; `UserProfile.add_fact` superseded every current value, so a second medication retired the first (add_fact consults it; keyed `medication_dose` supersession via `supersession_key`, PR #48). 2026-10-10 (decision-model intake C4): a fixed per-label constant standing in for a measured "confidence" — `utils/tone_detector.py:1769` `_LEGACY_ARBITER_CONFIDENCE` (read at :1902, :1993-1997) is one table per CrisisLevel, so a number that downstream gates treat as evidence strength carries no evidence; closed at the producer (single table, kept deliberately because the value is rendered in a prompt).
- Find: grep both halves of a collect/consume pair; grep a constant's hit sites and check they belong to one feature.
- Closure: F23 aligned; F35 not split.
- Status: partial.

### BC-17 Sentinel/prefix registered in one list, not all
- Mechanism: an error prefix is added to `API_ERROR_PREFIXES` but not the display map or junk filter (or vice versa).
- Incidents: 2026-08-14 `[Streaming Error` missing everywhere; 2026-09-03/04 `[OpenAI unavailable` registered but no display entry → CI red (CHANGELOG 08-14, 09-04 item 3); 2026-09-15 the `personal_claim_` telemetry prefix was registered at the debug-record copy sites but not in the deferred turn-row merge (`grounding_`/`storage_` only) nor the telemetry writer's task gather — every log-only row would have frozen at `pending` (caught by the delivery tests before the first live turn).
- Find: diff `API_ERROR_PREFIXES` against `_API_ERROR_DISPLAY`; `tests/unit/test_api_error_fail_fast.py`.
- Closure: parity test exists; no single registry ties prefix→display→filter.
- Status: partial.

### BC-77 Autonomy guardrail vetoes an explicit user request; dispatcher receipt still claims success
- Mechanism: a guardrail written to bound the model's OWN unprompted behavior (a per-session cap, a semantic near-duplicate skip, a rate limit) sits on the same execution path a user-forced request takes, so an explicit "save this" is silently vetoed by a rule meant for autonomous note-taking; the dispatcher above it emits a fixed success-shaped event/receipt regardless of the executor's result, so the loop's context and the progress stream both read "saved" while the store is unchanged, and the model narrates completion.
- Incidents: 2026-09-11 10:10 "jot down a note for this session: TA sessions are Saturdays at 11 CT" — the model called `create_daemon_note`; `DaemonNotesManager.create_autonomous_note` skipped it as a 0.879 near-duplicate of two poisoned self-notes; `_dispatch_create_daemon_note` still yielded `note_saved` and a "Self-Note Saved" round header; the reply said "Already covered".
- Find: for every executor reachable from a gate-forced or user-directed tool route, `grep -n "return None\|skipped" <executor>` and check whether the dispatcher keys its end event / round header off the executor's RESULT or off a constant; `grep -n "event_type="[a-z_]*_saved"\|_created"\|_sent"" core/agentic/tools.py` and confirm each sits under a result check.
- Closure: the request's provenance rides on the decision object (`SearchDecision.daemon_note_user_requested`, set wherever the gate-detected body override is applied) and the guardrail branches on it (cap and dedup skip bypassed, the near-duplicate still logged); the executor exposes the skip reason (`last_skip_reason`) and the dispatcher emits `note_skipped` / "Self-Note NOT Saved" unless the result string starts with the success prefix. Tests: `tests/unit/test_gate_action_offer_and_calendar_shape.py::TestA15*`.
- Status: partial — closed for `create_daemon_note` (2026-09-11); other autonomy-bounded executors (proposal capacity in `PendingActionsStore`, email/contact rate caps) not yet audited with the Find grep.

### BC-78 Exhausted budget enforced only at the leaf call; routing and self-description still promise the capability
- Mechanism: a metered external resource (API credits, a daily quota, sandbox minutes) is checked ONLY where it is spent — inside the provider wrapper, which refuses and returns an error result. Every layer that decides whether to USE the capability is blind to it: the classifier that routes the turn keeps its own default for the budget, the availability predicate covers configuration (API key, Settings toggle) but not the budget, and the capability block shown to the model says AVAILABLE. So a spent budget produces a full-cost turn — a routing LLM call, an agentic loop, N provider calls that all refuse — plus a model that has been told the tool works. Distinct from BC-13 (a flag gates one path and not its siblings: here no layer reads the budget at all), from BC-27 (a FALLBACK path omitting a check the primary enforces: here the primary path never had the check) and from BC-47 (the RESULT of a refused call being indistinguishable from a genuine empty one; this is about committing to the call in the first place).
- Incidents: 2026-09-11 the Tavily daily credit limit was reached at 19:11 (`credits_today: 104` against `daily_credit_limit: 100`); for the next three hours the gate's Tier-4 trigger kept classifying with a hardcoded `remaining_credits=100`, six turns were routed into 25-33 s agentic loops with zero web results, `get_tool_health()` reported `web_search: AVAILABLE`, and 83 searches logged "Daily limit reached. Remaining: 0.0" (this file's BC-32 and BC-46 entries cover the duplicate-classification and prompt-only-guard halves of the same evening). Adjacent: 2026-08-18 an out-of-credit OpenRouter 402 was streamed to the user as a raw payload rather than handled as an exhausted-resource state (CHANGELOG 08-21 usage-audit batch).
- Find: DM-31 (gated) for the code shape that lets a routing layer assert the budget — a public function whose live-state parameter carries a literal default; then, for each metered resource, `grep -n "remaining\|quota\|limit_reached\|can_search" <provider module>` and check whether (a) the capability's availability predicate includes the budget, (b) the routing classifier resolves the live number rather than taking a default parameter, and (c) the tool-health/status block reports the budget state; then `grep -c "limit reached" logs/daemon_debug_*.log` — a nonzero count with a turn recorded as "triggered" is the signature.
- Closure: for web search — `web_search_manager.live_remaining_credits()` (WeakSet of live limiters) + `WebSearchManager.budget_exhausted()`, the trigger's single `_resolve_remaining_credits`/`_apply_budget_veto` chokepoint (which leaves the classifier's other routing flags intact), the truthful `web_search: UNAVAILABLE (daily credit budget spent…)` health line, and `web_budget_remaining` on the turn record; the same batch's `_resolve_web_search_enabled` closed the sibling default the scanner found (`web_search_enabled: bool = True` — the gate was toggle-blind as well as budget-blind), and DM-31 now gates the shape repo-wide. Tests: `tests/unit/test_web_search_trigger_keyword_boundary_budget.py`, `tests/bug_class_guards/test_scanners.py::TestDm31LiveStateDefault`.
- Closure (2026-09-12 evening, adversarial review F3/F5): the single trigger veto was still not every entry path — the gate's Tier-1 keyword and freshness arms, the enhanced gatherer's synchronous heuristic fallback and the deferred-request redo each routed a search the budget could not fund, a surviving Tier-4 verdict routed with modes=[], and the veto blocked the local cache along with the provider. `paid_search_block_reason()` now judges every routing entry (a pasted URL is a free direct fetch and is not judged); the veto keeps the need (`evidence_needed`, `blocked_search_terms`, frozen `budget_remaining`) so the gatherer can serve an exact cached result with no provider call; the leaf itself admits atomically via `WebSearchRateLimiter.reserve()` (BC-38). Tests: `test_web_search_trigger_paid_search_budget.py`, `test_web_search_manager_budget_reservation.py`.
- Status: partial — closed for Tavily credits at every routing entry and at dispatch; OpenRouter model credits, Google API quotas and E2B sandbox minutes have not been audited with the Find above.

## C. Ordering, data shape, transport

### BC-18 Newest-first list consumed as oldest-first
- Mechanism: a store returns newest-first; a consumer slices `[-N:]`, `[:N]` or `[::-1]` assuming the opposite.
- Incidents: 2026-08-02 agentic digest served yesterday's turns; 2026-08-05 shutdown extractor dropped the newest turns; 2026-08-22 `_recent_distress_from_history`; 2026-08-27 four floor top-ups restored the OLDEST summaries; 2026-09-04 two more in `summarizer.py` found while migrating (RETRO §3.3; CHANGELOG 09-04 item 10).
- Find: DM-03 `tests/unit/test_ordered_slice_guard.py` (AST scan, content-anchored allowlist).
- Closure: `utils/ordered_slice.py` + the guard.
- Status: closed — a new un-allowlisted slice fails the guard.

### BC-19 List position treated as priority; parallel arrays assumed aligned
- Mechanism: positional iteration where order is not the priority, or `zip(documents, metadatas, ids)` with no length check.
- Incidents: 2026-09-05 admission iterated `PRIORITY_ORDER` positionally (INDEPENDENT F2); 2026-09-03 curation scans crashed on a missing parallel entry (CODEX 09-03).
- Find: positional loops feeding a running total without `sorted(key=priority)`; `zip(` over Chroma arrays without a length guard.
- Closure: sort by priority value; degrade missing entries to `None`/`{}`.
- Status: partial.

### BC-20 Writer/reader shape mismatch swallowed to an empty result
- Mechanism: a writer emits shape A, a reader assumes shape B, and a broad `except` turns the crash into "no rows".
- Incidents: 2026-08-28 corpus `{query,response}` vs retrieval `{content}` dedup keys never collided; 2026-09-09 `/api/graph` assumed a node list (F09); `get_ids_by_timestamp_range` passed ISO strings to numeric `$gte` — raised on every call since it shipped, `source_doc_ids` never written (F05); 2026-08-18 `add_summary` dict payload.; 2026-09-22 the memory TOP-UP (`core/prompt/builder.py` `_key`) keyed raw `query+response` while `_get_recent_conversations()` returns copies carrying the read-time personal-claim MARKER and BACKFILL recents are raw corpus dicts — the 08-28 `_canonical_turn_key` closure was bypassed by a second key; cross-section dedup removed a 14 K-char paste and the top-up re-added it 3/3 turns (`_canonical_turn_key` itself also split short marked/raw turns). Closed by `_topup_filler`/`_recency_floor_filler` + machinery-stripping key; 2026-10-08 `debug_memory_state` called `.count()` on the store's None collection placeholders (strict xfail since September; now reports "unopened", the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: DM-18 `rg -Pzo "except Exception[^\n]*:\n\s*(logger\.\w+\([^\n]*\)\n\s*)?return \[\]" --type py`; DM-07 build fixtures through the real writer; a driver validation message in the log beside an empty result.
- Closure: `_canonical_turn_key`; boundary conversion in `/api/graph`; `timestamp_epoch` + numeric query; explicit WARNING on malformed bounds.
- Status: partial — no schema layer; each found live.

### BC-21 Compare or coerce on the serialized form
- Mechanism: ISO strings sorted as strings; an int epoch handed to a `str` Pydantic field.
- Incidents: 2026-08-31 StackExchange `creation_date` int crashed deliberation after the budget was spent (F8); 2026-09-03 email sort on ISO strings with mixed offsets; 2026-09-10 `str(ActionType.X)` was compared with `ActionType.X.value`, so real pending cards never matched while plain-string fixtures did.
- Find: `sorted(..., key=lambda x: x["timestamp"])` on raw strings; Pydantic construction from raw API dicts without coercion.
- Closure: coerce at parse; parse instants before sorting; compare enum `.value` through `_action_type_value`.
- Status: partial — the cited sites are fixed, but there is no cross-type static guard against serialized-form comparisons.

### BC-22 Budget write-back corrupts a typed or keyed section
- Mechanism: the compressor `str()`s a dataclass or writes a compressed value back under the wrong key.
- Incidents: `WebSearchResult` stringified → web section dropped 2026-03-26 → 09-06; compressed RESPONSE overwrote QUERY (2025-11-28 → 2026-09-01); recent-conversation metering read only the response field (09-04).
- Find: `git log -S"<write-back line>"` to date; `STRUCTURED_SECTION_ADAPTERS` membership for every non-string section; DM-02 `test_budget_meters_rendered_sections`.
- Closure: `STRUCTURED_SECTION_ADAPTERS` (never a bare `str()`), `_TEXT_KEYS` single source.
- Status: partial — new structured sections need registration.

### BC-23 Metered key ≠ rendered key
- Mechanism: the budget meters a key nothing renders while the rendered key is unmetered and untrimmable.
- Incidents: 2026-08-14 `summaries`/`reflections` metered, `recent_summaries`… rendered (~5 K tokens invisible); 2026-09-05 formatter ignored a preformatted `text` field the meter recognized (INDEPENDENT F2).
- Find: `tests/unit/test_budget_meters_rendered_sections.py` (fails when a rendered key lacks a `PRIORITY_ORDER` row).
- Closure: the guard + `UNRENDERED_CONTEXT_KEYS`.
- Status: closed.

### BC-24 Floors and top-ups re-admit ungated or unbudgeted content
- Mechanism: a "never fewer than N" floor or a post-budget top-up restores items with no quality or size check.
- Incidents: 2026-08-18 `GATE_MIN_MEMORIES` forced 8 below-threshold memories into "Hey"; 2026-08-29 top-up refilled 1 → 30 ungated; 2026-09-05 floors ran after the budget and restored uncapped records (INDEPENDENT F1); upload bar 0.5 ≈ any text (08-14/27).; 2026-09-22 the survival top-up (`MEMORY_TOPUP_FLOOR`=3) re-admitted the very item cross-section dedup had just removed, three turns running (~1 K tokens each after middle-out).
- Find: `rg -n "min_results=|_FLOOR\s*=|TOPUP" --type py` and check for a margin and a post-floor re-measure.
- Closure: CM-08 survival-minimum doctrine (`GATE_FORCED_FLOOR_MARGIN`, `MEMORY_TOPUP_FLOOR`=3, `min_results=0` for notes); budget computed after floors.
- Status: partial — doctrine, not lint.

### BC-99 Priority admission lets one unbounded section starve the rest
- Mechanism: a budgeted assembler admits sections in priority order, each until the TOTAL budget runs out. A high-priority section bounded only by the total (a history list) consumes the whole budget, and every lower tier is emptied with no error — the log only lists "Sections emptied by budget". Floors run before the budget, so they cannot protect the lower tiers.
- Incidents: 2026-10-15 14:48 restart probe (temporal_recall): 26 prior-session [RECENT CONVERSATION] turns took ≈6.5 K of the 10 K budget after the profile; memories, both summary sections, reflections, git and wiki were all emptied. Debug logs: final prompts with 0 memories on 29% of 1,142 September builds, 47% of 278 October builds, 9 of the last 12. Priority admission arrived in ac6b858 (2026-09-05), after the 07-15 budget experiment that chose the 10 K budget, so the trim was never validated. 2026-10-18..20: the floor reserve covered only summaries/reflections, and `memories` (priority 5) was emptied on 37 of 54 builds (69%, avg 8,683/10,000 tokens spent before it was reached) incl. distress turns and a recall question — `memories` now joins `FLOOR_PROTECTED_SECTIONS` (key `prompt_memories_reserve_floor`=2, reserve share 0.15 → 0.25); turn records carry `memories_rendered`. Tests: `tests/unit/test_token_manager_memories_floor.py`.
- Find: `grep "Sections emptied by budget"` / `"BEFORE FINAL ASSEMBLY: memories count = 0"` over `daemon_debug*.log`; in code, any priority-sorted admission loop whose sections have no per-section cap.
- Closure: share caps inside the first pass of `TokenManager._manage_token_budget` — `memory.prompt_recent_prior_session_max_share` (0.40, prior-session turns) and `memory.prompt_recent_max_share` (0.50, the whole section beyond the newest `prompt_min_recent_floor` turns); the session rule is formatter's `_detect_session_boundary` via `current_session_prefix_len`. Both at 1.0 reproduce the old behaviour. Tests: `tests/unit/test_token_manager_recent_share.py`.
- Status: partial — recent_conversations only; no other section is unbounded today, and there is no guard against a new one.

### BC-100 Content-relative time words read as now-relative
- Mechanism: recalled text from an earlier day carries relative time words ("today", "tomorrow", "yesterday", "tonight") that were true relative to the day it was SAID. The renderer shows the item's timestamp but leaves the words bare, so a model writing on a later day copies them as if they were relative to NOW. Mirror of BC-96: there the stamp is wrong, here the text's own deixis is unanchored.
- Incidents: 2026-10-18 14:04 (Sunday) reply to "what did we talk about with my homework yesterday" restated Saturday's "finish HW 6 by end of day today", "HW 7 is due today for them" and "skipping the questions until today" as Sunday facts; the 10-17 synthesized reply made the same slip.
- Find: for every renderer of recalled text (conversations, memories, summaries, reflections, notes, profile facts), check that relative time words in the body are annotated with the item's date: `rg -n "anchor_temporal_references" core` lists the covered sites; a renderer of recalled text missing from that list is a candidate.
- Closure: ONE annotate path, `utils.temporal_resolver.anchor_temporal_references(text, said_on, now)` (the same resolution code as `resolve_temporal_references`), applied at each render chokepoint BEFORE clipping: `AgenticFormatter.format_recent_conversations` / `format_memories`, `PromptFormatter` memory/conversation item renderers. Tests: `tests/unit/test_temporal_resolver_recalled_anchor.py`.
- Status: partial — conversations and memories (agentic + base prompt); summaries, reflections, notes, profile facts, [LAST EXCHANGE FOR CONTEXT], [EARLIER TODAY], [THE USER'S OWN STATEMENTS] not covered; "last night"/"this morning" not resolved.

### BC-25 Downstream consumer blind to gathered evidence
- Mechanism: a planner digest, verifier, reuse gate or parallel task gets a narrower or different view than the answering model (hard-coded key lists; parallel context forks).
- Incidents: 2026-08-29 verifier never saw the retrieved syllabus; 2026-09-02 planner ran in parallel and reversed speaker/addressee (CLAIM_SUPPORT T02); 2026-09-06 `_CONTEXT_DIGEST_KEYS` omitted `user_uploads` (F3); 2026-09-07 reuse gate took any tool result as "evidence seen" (R3); 2026-09-20 `gui/handlers._run_doc_generation` passed `ctx.user_text` (180 chars) as the document generator's `source_material` while the attachment text existed only in `ctx.merged_input` on the SAME context object — the narrower view failed `DOCUMENT_PROVIDED_MIN_CHARS` and the generator ran RESEARCH mode on the literal request text, which was also taken as the topic/filename (fixed: `_attachment_source_material(ctx)` reads `merged_input` first).
- Find: diff every hard-coded key list (`_CONTEXT_DIGEST_KEYS`, `_RETRIEVAL_EVIDENCE_KEYS`, direct-rendered keys) against the rendered `PRIORITY_ORDER` keys; `rg -n "asyncio.gather" core/orchestrator.py` and check siblings share one built context.
- Closure: gather-then-plan; `_RETRIEVAL_EVIDENCE_KEYS`/`_BACKGROUND_EVIDENCE_KEYS`; uploads reserved first in the digest; source_material fed to the verifier.
- Status: recurs — no invariant that every gathered section is visible to every consumer.

### BC-26 Duplicate "canonical" write or render paths
- Mechanism: two code paths each believe they are the single merge/render/persist step.
- Incidents: 2026-09-04 attachments rendered twice in [CURRENT QUERY] (+ a third partial copy) — a 265 K-token turn; 2026-08-22 a third summary write path bypassed `add_summary`'s sanitize (CHANGELOG 09-04, 08-18 addendum); 2026-10-08 attachments parsed twice per turn — handler pre-parse and pipeline Stage 3 — ~5 s per PDF (ContextVar handoff of the handler's parse, PR #48).; 2026-10-14 two "did the user complete X" judges: `thread_store.check_quick_resolutions` (whole-message keyword overlap) vs `completed_plan_claims.completed_by_user` (clause identity+status, 09-06) — a pasted progress report auto-resolved three live threads, including the only stored statement of the correct course deadline.; 2026-10-15 quarantine wrote one of a record's two stored copies (BC-98).
- Find: grep every call site of a content-producing function; assert each file's content occurs exactly once in the rendered prompt (`test_file_processor_attachment_turn.py` template).
- Closure: one canonical merge in Stage 3; `_store_summary` sanitizes at entry. 2026-10-14: `completed_plan_claims.clause_reports_completion` is the single judge for both (DM-45).
- Status: partial.

### BC-27 Fallback path omits a check the primary enforces
- Mechanism: the secondary implementation of a step skips a validation, filter, budget or hygiene the primary applies (anchor vs neighbour; light path vs full; XML vs native).
- Incidents: 2026-09-05 light-context path bypassed the token budget (INDEPENDENT F1); 2026-08-31 `<propose_action>`/`<invoke>` skipped `forward_params` (F6); 2026-09-09 expander hygiene on neighbours only (F08); wiki fallback unfiltered (09-06); 2026-10-26 the web trigger's web-only pre-checks (conf-0 heuristic short-circuit, web toggle off) returned before the classifier ran, so the Tier-4 gate's non-web outcomes (memory/knowledge/doc/email/file) were never evaluated on a message without web keywords — fixed by `consult_for_routing`.
- Find: grep the guard-function name used in the primary branch and confirm it appears in every sibling branch; black-box: send the same input through each path.
- Closure: per-site; `_hygiene_block_reason()` centralized in the expander.
- Status: partial.

## D. State, concurrency, persistence

### BC-28 Derived-signal feedback latch
- Mechanism: a derived value re-enters as an upstream input with no reset (the floor's own CONCERN seeds the next turn and the persisted state).
- Incidents: `session_distress` always true 07-21 → 08-27 (422 floored turns); floor output persisted to `tone_state.json`; floored CONCERN counted toward `distress_threshold` (08-28); `"ice"` re-armed the floor for 30 min per paste (09-08) (RETRO §3.4).
- Find: DM-10 — `jq -r .tone_trigger logs/turn_records.jsonl | sort | uniq -c` weekly; a `distress_sticky_floor` share climbing, or constant `conf=0.43` runs, is the signature.
- Closure: CM-10 `TONE_FLOOR_CHAIN_MAX`, `allow_sticky_floor`, tracker holds on floored turns, `distress_grounding_max`; share fell 71 % → 7 %.
- Status: partial — bounded, not eliminated; new upstream false positives re-arm it.

### BC-29 Self-teaching store poisoned by a non-independent signal
- Mechanism: an adaptive exemplar/relation store learns from a corrupted or non-independent channel and reinforces the wrong verdict.
- Incidents: 2026-08-15 news share + "look it up" taught `no_search`; 2026-08-18 seven political statements; 2026-09-01 `temporal_recall` store at its 40 cap with vents; 2026-09-08 need-detector learned 13 exemplars from homework code incl. an injected marker (RETRO §3.14; CHANGELOG 09-08); 2026-10-08 the `used to` misroute (BC-04) TAUGHT the adaptive exemplar store a homework paste as temporal_recall — the regex verdict was its own teacher (PR #48).
- Find: any label at its cap (`python -c "import json;d=json.load(open('data/adaptive_exemplars.json'));print({k:len(v) for k,v in d.items()})"`); every `get_store().record(` call must sit behind a gate.
- Closure: CM-09 independent-channel teachers, tone/code/length gates, `purge_adaptive_exemplars.py`.
- Status: recurs — each adopter domain needed its own gate.

### BC-30 State scoped to the wrong lifetime
- Mechanism: a flag or cache that should reset at a round/turn/session boundary persists past it.
- Incidents: 2026-08-31 `_forced_action` never cleared across rounds (F13); expired token reported AVAILABLE (F15); `_conversation_depth` zeroed by restart so STM skipped the first 3 messages (08-05 round 3); 2026-09-10 an older calendar card blocked a fresh amendment/retry because proposal ownership was not scoped to the turn that minted it; 2026-09-10 (evening, BC-30/48 sibling) an agentic tool-loop turn resolved an unnamed "look at it" reference to a document uploaded five days earlier and asserted "You uploaded [it] today" — a retrieved file's actual upload date was not checked against the current turn/session, so a stale file read as freshly scoped to the live turn (probe-dump handoff T4).; 2026-10-15 `ResponseGenerator.generate_streaming_response`/`generate_full` called `switch_model()` inside coroutines, so a concurrent verifier, second turn or best-of candidate inherited the last model (fixed: `generate_async(route_model=)` per-call routing; guard `tests/unit/test_switch_model_in_coroutine_guard.py`). 2026-10-10 (decision-model intake C6): `DaemonOrchestrator._last_turn_signals` is one instance attribute (`core/orchestrator.py:1846` set, `:1893` reset) read later by the deferred post-response hook (`:400`, `:446`), so concurrent turns can overwrite the dict before the first turn's hook snapshots it; open — fix shape is a per-turn signal object passed through the hook.
- Find: attributes assigned once and read across boundaries with no reset at boundary start.
- Closure: per-site resets; `_has_recent_history`; pending-card ownership uses `_card_created_by_turn` and explicit supersession; `action_claim_guard.claims_fresh_upload` + a handlers post-check comparing the claim against `ActiveDocumentRegistry`/the upload roster's actual date (probe-dump B6).
- Status: partial.

### BC-31 Read-through cache not invalidated by the mutation path
- Mechanism: update/delete never clears the cache; a fingerprint/TTL is absent.
- Incidents: 2026-09-09 calendar cache after update/delete/partial create (F06); `MemoryExpander` served old text forever (F08).
- Find: DM-05 read-mutate-read on one live instance.
- Closure: `_invalidate_read_cache`; fingerprint + TTL + `notify_chroma_mutation`; `tests/unit/test_multi_collection_chroma_store_storage_repairs.py`.
- Post-push 2026-09-12: the procedural git index ended on September 2 while local commits continued through September 12; no runtime path synchronizes it. Repository status reports now read bounded local git history directly and admit compact records before older conversation within the same token budget. Historical questions retain the indexed hybrid path. `tests/unit/test_sep12_repository_status_context.py` (now `test_context_gatherer_repository_status.py`) exercises the deployed extractor, gatherer, builder and formatter.
- Status: partial — status-report freshness is closed at read time; the historical index still requires manual sync, and the calendar key lacks lookahead dimensions.

### BC-32 Cache-key inconsistency between call sites
- Mechanism: two callers of one cached operation derive different keys for logically identical calls.
- Incidents: 2026-09-05 web trigger ran twice per turn (gate `None`/100 vs gatherer live values); same query billed at two depths 11 s apart; 2026-09-12 the 09-05 closure DID NOT HOLD — bucketing the credit count only papers over a divergence while both callers land in the same bucket, and the gate's hardcoded default of 100 ("ok") vs the gatherer's live 0 ("none") split every turn after the daily limit was hit at 19:11 on 2026-09-11: 87 gpt-4o-mini classifications with 12 cache hits in one session, and contradictory verdicts for one message (18:58:35 should_search=True with terms "…2026"; 18:58:38 should_search=False, "philosophical discussion … does not require real-time information") — the gate's True routed a philosophy turn into a 24 s agentic loop while the RECORDED receipt was the gatherer's False.
- Find: DM-11 — two identical LLM-trigger or search log lines seconds apart; diff the arguments each call site passes. Then check whether any argument in the key has a per-caller DEFAULT: a default is a divergence waiting for the live value to cross a bucket edge.
- Closure: bucketed policy/credits key + shared in-flight task; `WebSearchCache._recent_by_query`; since 2026-09-12 the value itself is resolved at ONE chokepoint (`web_search_trigger._resolve_remaining_credits` → `web_search_manager.live_remaining_credits()`, a WeakSet of live rate limiters) so no caller can supply a different one.
- Status: partial — fixed for the credit/policy key; other cached operations have not been audited for per-caller defaults.

### BC-33 Non-transactional multi-step write
- Mechanism: the old state is destroyed before the new state or its recovery record is durable.
- Incidents: 2026-09-09 refdocs delete-before-insert (F02); curation mutated targets before the journal pre-image (F11).
- Find: DM-06 inject failure after the destructive step, before the recovery step; assert the pre-state reads back.
- Closure: CM-07 staged insert then delete; write-ahead `apply_started` + pre-images + `interrupted` recovery; `test_curation_engine_integrity.py`.
- Status: closed.

### BC-34 Undo built on replace semantics against a merge-only store
- Mechanism: "remove the key" cannot clear a value when the driver's `update()` merges; a replacing fake hides it.
- Incidents: 2026-09-09 `curation_quarantined` stayed True after "undo" (F01).
- Find: DM-07 apply→undo on `chromadb.EphemeralClient`, assert the stored metadata including absence.
- Closure: explicit neutral values; reject items with no defined restoration; fake corrected to merge.
- Status: closed.

### BC-35 Non-atomic or colliding store writes
- Mechanism: direct `open(path,'w')` for a store, or every writer sharing `path + '.tmp'` so concurrent writers interleave.
- Incidents: 2026-07-14 `entity_aliases`/`claim_index` direct-write; 2026-09-09 `safe_json` shared temp name corrupted under concurrency (F03); 15 hand-rolled `.tmp` writers found by grep.
- Find: `rg -n "\.tmp['\"]|with_suffix\(.*tmp" --type py` outside `utils/safe_json.py`; `tests/unit/test_atomic_writer_guard.py`.
- Closure: `mkstemp` + fsync + `os.replace`; `atomic_write_text`; engine op lock; the guard test.
- Status: closed.

### BC-36 Corrupt or wrong-shape store loaded as empty state
- Mechanism: a load failure (or valid JSON of the wrong shape) is treated as "no data" and the next save wipes the user's data.
- Incidents: 2026-07-14 every JSON store silently reset on corruption; 2026-09-03 wrong-shape `user_profile.json` would have been accepted (CODEX 09-03 item 1).
- Find: each `safe_json` loader raises `CorruptStoreError`; each has a shape validator (`profile_shape_error` exists for the profile only).
- Closure: `utils/safe_json.py` quarantine-and-raise; `profile_shape_error()`.
- Status: partial — shape validation only on the profile.

### BC-37 Processes fighting over shared state (script/test vs daemon)
- Mechanism: a script, a test run, or a second daemon instance writes a store the daemon holds in memory; the daemon's next save (or a restore) clobbers or resurrects it.
- Incidents: 2026-08-05 curated profile writes wiped by the daemon's save; 2026-08-21 the guard itself defeated by a relative-path launch; 2026-08-22 pytest seeded the live floor via `tone_state.json`; 2026-09-01 a lazily-importing test wrote prod `pending_actions.json`; 2026-09-02 48 synthetic facts + 35 edges live from a calibration script; 2026-09-05 `graph_junk_cleanup.py --apply` had no guard. 2026-09-19 sixteen store-writing scripts' `_daemon_running()` fell back to `return False` (or the cmdline heuristic with the known relative-launch hole) when `utils.daemon_guard` could not be imported — fail-open; now fail closed (`tests/unit/test_script_daemon_guard_fail_closed.py`). 2026-09-20 `tests/unit/test_insight_mode_handler.py::test_assessment_kind_runs_assessor` reached the REAL `DocumentGenerator.save_prewritten` (agree-verdict doc save) with no sandboxing and wrote 61 files into the owner's real `documents/` tree over several weeks, plus stray index rows (fixed: conftest autouse `_sandbox_generated_documents` patches `app_config.DOCUMENT_OUTPUT_DIR` to `tmp_path`; pinned by `test_documents_dir_is_sandboxed`). 2026-09-21 `hooks/pre-push` asked `daemon_running()` about the CLONE's root (the live Daemon invisible; the 09-14 hard reset), and the rewrite's first draft probed once, minutes before the 8G pass (referee finding; now re-probed immediately before it). 2026-09-22 review: pre-push contract fixtures inherited DAEMON_LIVE_REPO_ROOT from the owner shell, making isolated-root tests depend on the live process; fixture environments now clear it and allow explicit per-test injection.
- Find: DM-17 `grep -L daemon_guard scripts/*.py | xargs grep -l -- --apply`; `rg -n '"data/' tests/ | grep -v conftest`.
- Closure: CM-11 `utils/daemon_guard.py` (cwd-based), `DAEMON_TEST_MODE`, sandbox-only scripts, `sys.modules["main"]` alias.
- Status: partial — `logs/actions_audit.jsonl` still has no test sandbox; each new store needs its redirect.

### BC-38 Check-then-act race
- Mechanism: a guard is evaluated but the resource is acquired later, leaving a window.
- Incidents: 2026-09-05 chat turn-lock checked before the stream, acquired in the generator (INDEPENDENT F4); SSRF guard resolves DNS then httpx re-resolves (F34, deferred); 2026-09-12 `WebSearchRateLimiter.can_search()` read the daily counter, `search()` then awaited, and `_execute_search()` recorded usage only at the end — two concurrent QUICK searches (reachable through `multi_search`'s concurrent sub-queries) both passed against a 1-credit limit: 2 provider calls, 2 credits charged (adversarial review F5; this mechanism, not proven to be the cause of the 2026-09-11 104/100 total); 2026-09-12 (follow-up review F2) the same shape one level down — the reservation was validated at `reserve()` time but spent at dispatch time with no date check, so a STANDARD search reserved at 23:59 whose extraction dispatched at 00:01 charged the closed day: the limiter opened the new day with 0 charged and its full budget free, and `fetch_url_content` ignored `spend()`'s return before the billed Tavily call. 2026-09-21 see BC-37 (the pre-push Daemon gate); 2026-10-08 a resend 4 s after a completed turn ran a full second turn: the in-flight key was popped at turn end and the corpus write landed ~6 s later (storage awaited the claim check), so both duplicate guards were blind (in-process completed-turn record, PR #48; the three bypass store sites, the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: does reservation precede the return/yield point? For a metered budget: is the admission check separated from the usage write by an `await`? For a day- or period-scoped hold: is the period re-checked where the cost is actually committed, and does every caller act on `spend()`'s result?
- Closure: reserve before returning; SSRF deferred; 2026-09-12 `WebSearchRateLimiter.reserve()` holds the estimate before any await, `SearchReservation.spend()` charges each billable stage on dispatch (a dispatched call is never refunded; the DEEP link stage is trimmed to what the hold can fund), `settle()` runs in a `finally` against the reservation's own date, and the Tavily fetch fallback is budgeted the same way. Tests: `test_web_search_manager_budget_reservation.py`. Follow-up: `_reservation_spend` re-books a prior-day reservation onto today's budget with an empty hold before charging (`SearchReservation.day_used` is what settles), so a post-midnight stage competes with today's reservations and is refused when today is full; `fetch_url_content` dispatches only after a successful `spend()`. Tests: `test_web_evidence_receipt_budget_outcomes.py`.
- Status: partial.

### BC-39 Lock guards construction, not initialization
- Mechanism: the singleton lock wraps instance assignment, not the expensive `.load()`.
- Incidents: 2026-09-05 two threads cold-loaded the multi-GB FAISS index (F6); CLIPManager load vs warmup/upload overlap (B6 S1).
- Find: for each lazy singleton (`clip_manager`, `semantic_search`, `memory_retriever._cross_encoder`), does the lock wrap load?
- Closure: instance load locks; `test_semantic_load_concurrency.py`.
- Status: closed.

### BC-40 Cancellation does not reach thread-pool work
- Mechanism: timing out an await abandons the coroutine; the executor thread keeps running against torn-down state.
- Incidents: 2026-09-03 shielded next-chunk task after disconnect; 2026-09-05 a timed-out wiki search kept loading 54 s later (F6, flagged unresolved); zombie USB-stalled wiki threads (07-15).
- Find: `asyncio.to_thread`/`run_in_executor` under `wait_for` with no cooperative flag in the thread body.
- Closure: dedicated executors + in-flight semaphores (skip when saturated); disk work itself not cancellable.
- Status: open.

### BC-41 Eager expensive acquisition blocking the turn
- Mechanism: a sandbox, model cold-load or O(n²) scan runs synchronously or unconditionally before it is known to be needed.
- Incidents: 2026-09-08 26 E2B sandboxes created, 13 at zero executions (F5); 2026-09-10 CLIP cold load blocked the same turn 36 s (B6 S1); 2026-08-29 700 keywords × 800 candidates (20 s); 2026-10-08 the duplicate attachment parse (BC-26) sat on the turn path before prompt build (PR #48).
- Find: DM-11 "Created … sandbox" vs "0 executions"; blocking library calls inside `async def` not wrapped in `to_thread`.
- Closure: `LazySandboxSession`; `asyncio.to_thread` in the visual pipeline; `KEYWORD_MATCH_MAX_KEYWORDS`.
- Status: partial.

### BC-42 Shared mutable object returned by reference
- Mechanism: a cache accessor returns its internal dict; `from_dict` pops from the caller's dict.
- Incidents: 2026-09-03 email cache by reference; snapshot `from_dict` mutating input (CODEX 09-03).
- Find: `return self._cache` without copy; `.pop(` on a parameter.
- Closure: defensive copies.
- Status: closed.

### BC-43 Liveness recorded only at operation end
- Mechanism: the heartbeat the idle watchdog reads is poked at completion, so slow work looks idle (or, inverted, in-flight work blocks shutdown forever).
- Incidents: 2026-09-09 a 36 s in-flight image call looked idle and the owner killed the daemon (FOLLOWUPS #7); 2026-10-08 RECURRENCE in a different signal — a turn's completion became visible to the resend-dedup guard only when its corpus write ended (~6 s after delivery, behind the personal-claim check), so an identical resend ran a second full turn (completed-turn record registered at delivery, PR #48 + the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: grep heartbeat call sites; at least one precedes the first blocking step. For any guard that reads a store to detect "already done", check when that store is written relative to the moment the user sees the result.
- Closure: poke at ingress + age-bounded `has_inflight_turns(max_age_s=)` (B6 S3).
- Status: partial — downgraded 2026-10-08: the closure fixed one signal (the idle watchdog's heartbeat) and nothing generalised it; any other "state visible only at operation end" signal (dedup, completion, readiness) needs the same at-ingress/at-delivery registration and has no guard.

## E. Model output and epistemics

### BC-44 Model/stream artifacts leaking to display or storage
- Mechanism: provider quirks (literal `<thinking>` tags, trailing `e`, `<|sep|>`, degenerate loops, raw 402 JSON) reach the bubble, the corpus or the log.
- Incidents: 2026-08-03 trailing `e`; 08-14 raw 402 streamed three times; 08-22 tag shell; 08-31 3.5-min degenerate loop; 09-03 `[OpenAI unavailable` (50 docs) (RETRO §3.8); 2026-09-20 the same trailing-`e` artifact hit a NEW shape — `DocumentGenerator.classify_deliverable`'s exact-word label compare read kimi-3's `"DERIVATIVEe"` as no label, intermittently mis-routing to the wrong deliverable branch (fixed: prefix-based label match, not just exact-word); same evening, a NEW LLM-output consumer, `compose_from_material`, skipped the shared edge sanitizer entirely — `<|sep|>` leaked into a saved document, hid the H1 from `_extract_title` (title fell back to "SUMMARY"), and printed in the exported `.docx` (fixed: applies the same `ResponseParser.strip_trailing_stream_artifact`/`strip_stream_special_tokens` cleanup `generate()` already had). 2026-09-21 kimi-3 ended a reply `<|close|>think<|sep|><|open|>response<|sep|><|close|>message`; `_EDGE_SPECIAL_TOKEN_RE` stripped only runs of PURE tokens, and this run ends in a bare channel word → displayed and stored (0278d90).
- Find: every stream consumer routes through `sanitize_for_storage()` and `strip_trailing_stream_artifact` (source-level guard asserts ≥4 handler sites); `jq -r .response logs/turn_records.jsonl | rg '^\['` for unregistered error shapes.
- Closure: `sanitize_for_storage` steps 7–8, `looks_degenerate_stream`, `API_ERROR_PREFIXES` registry; `tests/unit/test_stream_artifacts.py`.
- Status: recurs by nature — each model swap can add a shape.

### BC-45 Shown ≠ stored ≠ recorded
- Mechanism: a post-generation mutation updates one of display/storage/debug record and not the others.
- Incidents: 2026-08-28 review gate's only production "fix" was a silent swap (→ log-only); 2026-08-31 agentic debug record built before grounding ran, `grounding_corrected` set before integration (F9/F24); 2026-09-08 no-round line stripper mutated display only — fences vanished from the bubble, history intact (F1/P0).; 2026-09-22 the personal-claim background audit ran over the DELIVERED text including the action-guard suffix (`gui/handlers.py` suffix appended, then the audit received `display_output`): receipt 6 candidates / 3 insufficient on a reply whose only unsupported material was the guard's own notice; the stored reply carried the marker. Closed: audits and grounding read the pre-suffix reply; digests hash machinery-free text. 2026-09-22 review: sequential grounding and personal-claim correction stages both read a frozen original answer, allowing the later revision to discard the earlier one; preserve the latest revised body separately from delivery notices.
- Find: two co-existing variables (`display_output` vs `final_output`) not updated from one function; `_answer_bodies_agree` parity guard absent at a new mutation site.
- Closure: whole-bubble replacement yields; `_capture_delivery` after mutations; log-only parity guard.
- Status: partial — each new mutation path has violated it once.

### BC-46 Prompt instruction loses to a structural input or model prior
- Mechanism: prose tells the model X; an attached image, an offset convention or a self-belief about tool access wins.
- Incidents: vault screenshot narrated (07-14, again 08-27); `13:00:00-04:00` emitted three turns despite "ET = America/New_York" (09-01); "I don't have calendar access" with healthy OAuth (08-29); planner invented a birthday (09-03); a forced calendar proposal invented 17:00 despite its own reasoning saying the time needed confirmation (09-10) (RETRO §3.5; calendar forced-action handoff); 2026-09-10 (evening) a calendar-create card was minted with `start_time="15:00:00"`/`end_time="16:00:00"` — a bare clock time with no date — and failed only at approve time ("invalid ISO 8601 start/end time"); nothing validated the full-ISO-datetime shape structurally before the card was created (probe-dump handoff T6/probe 2); 2026-09-10 round 3, T2 — a forced round instructed the model to call `propose_action` for a calendar request, but the model refused ("We actually already locked this one in… Approving that card puts it on your calendar"), its own PRIOR narration in `[RECENT CONVERSATION]` outweighing the current-turn forced-tool instruction; no card resulted despite the retry; 2026-09-12 the web-search trigger prompt is TOLD the budget ("Available search budget: 0 credits") and returned should_search=True anyway on six turns after the daily limit was hit, each spending 25-33 s in an agentic loop whose searches all came back "Daily limit reached" (83 of them between 19:11 and 22:14 on 2026-09-11). 2026-09-27 (09-26 21:05) the 10-turn [RECENT CONVERSATION] window was headed "Session: Today, 20:42–21:04" — the display cap's edge rendered as the session start, and the model reported 8:42 PM for a session that began 18:23; the header now says "showing the last N of M turns (session began HH:MM)".
- Find: DM-20 — every prohibitive prompt instruction (`never|don't|do not`) must have a deterministic sibling (gate, executor check, post-check); for a forced-round refusal specifically, check whether the refusal's stated reason quotes the assistant's OWN earlier turn.
- Closure: CM-03 executor/backstop functions (`wall_clock_time`, `get_runtime_action_health`, `weekday_date_mismatches`, `unsupported_key_points`, `calendar_times_ungrounded`, visual-intent gate); calendar datetime validation at PROPOSAL time — reject-and-retry when start/end is not a full `YYYY-MM-DDTHH:MM:SS`, with deterministic weekday/clock-time backfill from `wall_clock_time()` (probe-dump A2, "validate at parse"); for the 2026-09-12 budget instance, `web_search_trigger._apply_budget_veto` is the deterministic sibling that makes the prompt's budget line unnecessary; the forced round's own "[PENDING CARDS] none — any earlier 'queued'/'locked in'/'re-queued' wording was NOT backed by a card" prompt line (round 3 A11) plus a deterministic mint-anyway fallback when the model still declines and a weekday/time/title all resolve.
- Status: recurs — bespoke backstop per incident; the T2 refusal is the first instance of the model's OWN prior narration (not an image or offset convention) as the overriding "structural input", closed only for the calendar forced-round path.

### BC-47 Failure or not-run collapsed into a valid empty result
- Mechanism: timeout/unavailable/never-ran is encoded like a genuine negative — in code (same return shape) or in the prompt (`web_search=ON(0)` for both "0 results" and "never ran") — so downstream, including the model, cannot tell "nothing" from "couldn't check". The MIRROR is the same class: a genuine "found nothing" encoded as a failure (2026-09-15), so a shadow-mode measurement counts clean audits as broken ones.
- Incidents: 2026-09-15 (mirror) the personal-claim audit whose only claim was a well-formed restatement of the user's message — dropped correctly, nothing survived — was recorded `failed/invalid_verdict`; now `checked/no_claims` with the dropped count, `invalid_verdict` only when a MALFORMED claim is why nothing survived; 2026-09-05 classifier timeout reused the no-search verdict; 2026-09-06 failed plan = zero events; 2026-09-09 verifier timeouts recorded `complete` (B6 follow-up); 2026-09-09 the model narrated "my web search came back empty" from `ON(0)` when no search ran (HANDOFF_20260910_web_search_gap); 2026-09-12 (follow-up review F3) a PARTIAL budget refusal collapsed into success — `multi_search` joined sub-query errors only when no page came back, so with one credit and two sub-queries the refused one vanished (`error=None`, receipt `blocked=None`, no notice), and a URL fetch whose free layer found nothing and whose billed fallback was unaffordable returned a bare `[]` that rendered as a generic "Could not fetch". 2026-09-21 `hooks/pre-commit-privacy` exited 0 when `config/privacy_terms.local.txt` was absent, so "no list" read as "no match"; same day `hooks/pre-push` read a failing `git status` through a process substitution as a clean tree (693da3c, 8fdcffc). 2026-09-27 the Gmail OAuth token was revoked (invalid_grant) from ~09-23; `GmailProvider.search` returned `[]` on the credential failure, `EmailService` cached it, and the tool rendered "No emails found" + "Searched: Gmail" (coverage computed BEFORE the fetch) — five replies said "came up empty", one concluded the mail was in Outlook. Closure: `GoogleAuthManager.auth_failure`, provider `unavailable_reason()`, `provider_coverage()['failed']`, no cache on failure, explicit EMAIL SEARCH FAILED tool result (`test_sep27_email_auth_failure.py` (now `test_email_registry_auth_failure.py`), `test_email_provider_failure_parity.py`); 2026-10-08 web-trigger JSON truncated at its token cap surfaced as "Classifier unavailable" — indistinguishable from a provider failure (cap raised, PR #48; distinct "Classifier output unparseable" label, the follow-ups batch (branch fix/oct08-followups-batch)); ThreadExtractor returned [] on call/empty/unparseable failure = "no threads" (raises ThreadExtractionError, the shutdown caller logs it, the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: any except/timeout branch returning the negative-verdict shape without a `source`/`reason` discriminator; feature labels built from result counts instead of decisions; any aggregation that keeps an error only when the merged result is empty.
- Closure: CM-05 tri-state outcomes (`source=fallback`, `grounding_status`, "unavailable not zero" doctrine); web labels now derive from `web_search_decision` and distinguish not-triggered, zero-result and error outcomes (09-10); 2026-09-12 (adversarial review F4) a budget-blocked search is its own outcome end to end — the trigger decision keeps `evidence_needed`/`blocked_reason`, the gatherer receipt records `requested`/`blocked`, and `utils/web_evidence_receipt` appends one delivery-time notice ("I couldn't run a fresh web search because today's search budget is used up…", partial wording when fetched or cached pages were still used) on both answer routes, identically in display and storage. Before it, 14 turns on 2026-09-11 answered from priors with no disclosure. Follow-up: the refusal is TYPED, not inferred from an error string — `WebSearchResult.blocked`/`MultiSearchResult.blocked` ("budget") survive aggregation even when other sub-queries returned pages, `FetchedPages(blocked=)` → `BlockedFetchText` → `SearchRound.blocked` carries a refused fetch fallback, and the gatherer and receipt read those fields, so a partial refusal gets the partial notice. Tests: `test_web_evidence_receipt_budget_outcomes.py`.
- Status: partial.

### BC-48 Confabulated action-completion claim
- Mechanism: the reply asserts an action completed without supporting execution evidence or a user completion report; suggestions and intentions can be promoted to completed events.
- Incidents: 2026-09-01 "Re-queuing… Approve that one" with nothing queued; 2026-09-07 "Confirmed — creating the recurring event now"; expired proposal re-served as "Queued"; 2026-09-10 "Queued up" / "Queuing it now … approval card pop up" shipped with no backing card; 2026-09-15 the enhanced reply claimed the user finished and uploaded a résumé from a contemplated upload and the assistant's own advice (audit: `docs/archive/AUDIT_20260915_personal_event_grounding.md`; also BC-46/58, with a BC-70 receipt gap).
- Find: `claims_pending_card()`/`_COMPLETION_PATTERNS` match with empty `proposed_kinds` and `executed_kinds` for assistant actions; replay user-event claims through the deployed guards and compare against role-preserved reports (09-15 exact and wrapped replies bypass all four checked guards). General user-event entailment checker remains proposed.
- Closure: `core/action_claim_guard.py`, `NO_CARD_NOTICE` backstop for assistant tool claims. Personal-event completions (2026-09-15): `core/personal_claim_check.py` — role-preserved evidence + a semantic auditor whose claim/source spans are validated exactly and whose supported user completions need USER-role evidence; `omit_unsupported_claims` in `correct` mode; receipts persisted and marked at retrieval by `utils/personal_claim_provenance.py`. Runs on both routes regardless of tone/planning/prefilter; default `log_only`.
- Status: partial — assistant tool claims per-incident; the general user-event boundary is deployed in shadow (log_only) pending precision measurement and a live canary before `correct`.

### BC-49 Mid-loop narration shipped as the answer
- Mechanism: decision-answer reuse or the synthesis call ships "let me aim at…" as the final response.
- Incidents: 2026-08-28 promissory check read only 150 chars; 2026-08-29 synthesis call unguarded; 2026-09-07 question-list clarification passed as an answer.
- Find: telemetry `agentic_narration_recovered`; every final-answer call site runs `_PROMISSORY_RE`/`_LOOP_META_RE`/`narration_shaped_final`.
- Closure: whole-text checks at both call sites; `regenerate_final_answer`.
- Status: partial.

### BC-50 Verifier's own false corrections
- Mechanism: a post-answer LLM judge with a narrow view flags correct answers at high confidence and the integrator ships the correction.
- Incidents: 2026-08-29 correct semester flagged 0.9; Saturday→Sunday invented; 2026-09-01 correct Sep-13 rewritten to Sep-6 at 1.00 against its own source; PSA spliced over the user's own figure (09-02). 42 fires → 25 shipped corrections, ≥9 false, 0 documented true.; 2026-09-22 DETERMINISTIC sibling: the calendar STATE-claim backstop (`gui/handlers.py`) corrected "sleeping til 10 when you had a noon appointment" — the user's own report in the same message — because it checked the clause only against gathered Google events; shipped `> ⚠️ I don't see that on your calendar — nothing was created`, stored, re-rendered next turn. Closed: `_calendar_claim_user_corroborated` (the clause's own calendar noun found in a user-authored span = evidence). 2026-09-22 review: sharing a generic calendar noun admitted a request or negated mention as corroboration for a fabricated calendar-state claim; evidence must match the asserted proposition, not just its vocabulary.
- Find: DM-10 `grounding_flagged` rows whose flagged span overlaps the source material; precision ledger.
- Closure: CM-04 `GROUNDING_MODE=log_only`; deterministic demotions (`claim_date_user_stated`, `_is_safety_psa`, advice-shaped verdicts).
- Status: partial — correct mode unproven.

### BC-51 Attribute or count inferred from a label, not the user's words
- Mechanism: a topic label, graph edge, planner point or narrative asserts species/role/event/duration/count the user never stated.
- Incidents: 2026-09-03 cat called a dog (edge + label + planner aligned); "birthday celebration" from "turned 2"; 2026-09-04 "withdrawn from the semester" vs a one-course drop; 2026-09-05 "six consecutive days" copied across days.; 2026-09-22 the STM paraphrase "Confirm whether to attend…" refined a first-person status update to `factual_recall@0.60` via `_STM_KEYWORDS["confirm"]`, injecting the FACTUAL RECALL style block on "I looked yesterday just two but I will check again…". Closed: recall targets skipped on `is_self_report`; 2026-10-08 a bare dose with no drug named was stored as `medication_dose` beside another current `medication_name`, so readers paired them as that drug's dose (unbound doses rejected before mutation, PR #48).; 2026-10-13 a calendar label "MGT 6203 HW 4 Due" was attached to a different course's "HW 4" ("sim HW 4 isn't due until the 25th"). 2026-10-16 recurrence-NAMED relations (`eating_habit`, `sleep_pattern`, `study_habit`, `social_habit`) were stored from ONE evening: `eating_habit = orders food after completing homework` (empty excerpt) became "you've earned the food order" in a 10-15 reply; the classifier treated bare "every" ("every chapter") as recurrence, let a habit cue beat "plan to"/"used to" framing, and classified the sentence, so a neighbouring clause's "every day" made a one-off a habit. Closed: CLS-1..CLS-5 (time-unit `every`, same-clause intent framing, winner-clause scope, one recurrence-name gate at the provenance join + the regex producer, learned relations counted after the join on source dates).
- Find: `ResponsePlanner.unsupported_key_points`-style overlap check; `utils/streak_claims.py`, `utils/status_claims.py`, `completed_plan_claims` post-checks; DM-27 corpus-replay planner canary (see BC-73) catches the same shape one stage earlier, at resolution time.
- Closure: those modules + `GraphMemory.edge_is_suppressed`. 2026-10-16: `fact_source.recurrence_claim_supported` (scoped kind == habit + sentence frame check), `classify_claim_time_for_object`; detector `scripts/report_claim_contamination.py` (`recurrence_unsupported`/`recurrence_no_evidence`).
- Status: recurs — bespoke checker per incident shape.

### BC-52 Lossy multi-hop derivation; stale claim resurfaces unrevalidated
- Mechanism: a stage builds from the previous derived artifact (note → narrative), keeping one value per predicate; older claims re-enter without checking newer statements.
- Incidents: 2026-09-02 "six days" vs "two weeks" flattened in the narrative (CLAIM_SUPPORT T04); 2026-09-06 completed plans still shown pending, streak warnings quoting a discarded claim (AUDIT 09-06).; 2026-09-22 (a) the same STM refinement TAUGHT the sentence as a factual_recall exemplar (n=40) — a label derived from an LLM paraphrase, not the user's words, entered the learner (closed: recall-family teaching needs the cue in the user's text); (b) "fair's Sunday" for Monday 2026-09-28 — the model copied Daemon's own 20:41 weekday error from [RECENT CONVERSATION]; [GOOGLE CALENDAR] rendered no weekday (closed: weekday in every calendar line); 2026-10-08 a verbless weekday-run past episode ("Saturday Sunday Monday …") stored claim_kind "unknown" and rendered as current state; a past-tense report without an anchor fell through to "plan" (consecutive-run episode rule with a first-person/past-cue guard; past-tense-without-anchor → unknown, PR #48).
- Find: generators whose declared input is another generator's output and do not cross-check the transcript; `remove_stale_streak_claims` post-check.
- Closure: `build_temporal_claim_audit`; streak ledger; narrative status-claim check.
- Status: partial.

### BC-53 Speaker attribution lost across merge, clip or extraction
- Mechanism: mixed User/Assistant text is labeled as one speaker after clipping or when the merged field is searched instead of `user_text`.
- Incidents: 2026-09-06 provenance labeled assistant text as user statements; `search_keyword` ran on the merged attachment text (AUDIT 09-06 items 3–4).
- Find: `.get("query")`/`.get("response")` used where a `user_text` field exists.
- Closure: speaker-split provenance, `search_keyword(authored_only=)`, corpus `user_text`.
- Status: closed for cited sites.

## F. Fact extraction

### BC-54 Fact provenance failure (unsupported span)
- Mechanism: a stored triple's excerpt does not establish the claim — quoted/pasted text, third party, prospective clause, negated clause, relayed agent text.
- Incidents: `lived_in=Atlanta` from song lyrics (09-02); `enrolled_in` from a quoted email superseded a curated fact (09-03); `took=melatonin` from "ready to take" (09-08); `works_on="streak-count ledger…"` from relayed status text (09-05).
- Find: DM-21 `scripts/report_claim_contamination.py` (read-only, runs the deployed `find_supporting_user_span`).
- Closure: `memory/fact_source.py` (user-authored span, quote/response exclusion, cue families, clause negation, `completion_claim_prospective`, `[relay]`/`[test]` blocks).
- Status: recurs — new cue families keep being added.

### BC-55 Junk-object admission
- Mechanism: `_is_junk_object` lacks the exemption/rejection family for a new object shape.
- Incidents: "for a bit" (08-02); `has_dad="dad is picking up at 5:30"` (09-03); `works_on="this assistant"` (09-05); `gym_schedule` from a calendar request (09-08).; 2026-09-22 graph node `again` (created 2026-08-10) passed `is_junk_entity` (also `lol`), was matched from the query word and seeded graph context + the ranker boost ("again is two weeks ago"). Contained: untyped lowercase stopword candidates are filtered using spaCy's maintained lexicon; name evidence is preserved rather than assuming stopwords can never be names. 2026-09-22 review: a stopword lexicon also contains possible names such as May; graph filtering now preserves named-entity type and original casing, and subject/object/extraction/expansion paths have counterexamples (DM-39). Untyped lowercase homographs remain ambiguous; 2026-10-08 the shutdown LLM extractor stored a tiredness value under `pain`, superseding a real pain fact (the supersession fix limits the damage; no relation/object coherence check exists yet).
- Find: `scripts/purge_junk_facts.py` dry-run against the deployed predicate; `ProfileJunkFactCurator`.
- Closure: regex families widened per incident; curation card.
- Status: recurs.

### BC-56 Polarity inversion
- Mechanism: a positive-preference triple stored from negated or cursed text.
- Incidents: `likes | my fucking life` and three more (08-02); `_canonicalize_preferences` rewrote co-occurring triples.
- Find: `purge_junk_facts.py` inversion scan; `tests/unit/test_fact_junk_polarity_guard.py`.
- Closure: `_polarity_conflict` on both extractor paths.
- Status: partial.

### BC-57 LLM sentinel string treated as literal data
- Mechanism: a planner emits `"null"`/zero phases; structural validation passes it through.
- Incidents: 2026-09-06 `"null"` end date killed the pattern channel; zero-phase spec.
- Find: date/window parse sites matching literal `"null"|"none"|"tbd"|""` before arithmetic.
- Closure: sentinel normalization, per-phase drop, deterministic two-phase fallback.
- Status: closed.

## G. Coverage and generalization

### BC-58 Guard covers only the first-observed path
- Mechanism: the fix lands where the incident was seen; structurally identical siblings (read sites, sibling generators, other collections, other display paths) stay unguarded. The project's meta-class.
- Incidents: artifact strip covered storage + enhanced only (08-14); species guard ingestion-only until read sites (09-03); `backup_targets` missed every store since 07-14 (09-01); `weekly_notes_generator` missed when daily/monthly were fixed (09-01); privacy scrub covered git only, not the share surfaces (09-02); chroma junk curator never touched `user_profile.json` (09-05); the pending-action filesystem guard allowed the canonical state file but blocked its atomic temp siblings (09-10); action-offer and completion guards omitted phrases emitted by the assistant itself (09-10); 2026-09-10 (evening) the same-day 0aeffb7 batch closed web-trigger over-fire for PUBLIC-NEWS-statement shapes (`public_actor_statement`) but left the sibling PERSONAL/ACTION-shaped path unguarded — a 14 s Tavily search still ran for a personal medication-dosing question and a forced calendar-create round still burned 7.8 s web + 3.6 s wiki (probe-dump handoff T2, T6); 2026-09-10 round 3 — the round-2 fix for `is_status_report` (and its `is_self_report`/`is_request_shaped`/`is_note_save_request`/`is_personal_doc_search`/`is_casual_acknowledgment` siblings) closed the CLEAN probe-text string only; the live client sends the same message LINE-WRAPPED ("...a new doc I\n  think will be helpful"), and every one of those shape predicates went blind on the wrapped form even though the regression test for the clean form passed; 2026-09-12 (evening) the claim-grammar fix had to reach `annotate_unverified_action_claim` as well — it calls the same regexes directly, so fixing the two public predicates alone would have left the wrong `[unverified action claim]` markers on rendered memories — and the two web-search term producers (`_classify_with_llm_unified`, `WebSearchManager.decompose_query`) each carried their own strip-location-then-add-school block. 2026-09-19 Fast Mode lowered `core.prompt.builder` limits but restored them into `config.app_config`, and only on the enhanced path (duel/doc-gen/agentic returned first) — builder stuck at 10/5/8 until restart; `main._shutdown_requested` was one permanent latch for BOTH the idle monitor's flush and the exit shutdown, so after the first idle hour the monitor stopped and the exit run returned silently (9 of 129 processes since 09-02, 113 turns without session reflection). 2026-09-21 the privacy scan matched case-sensitively; five of the seven leaks were lower-case. Case-insensitive matching alone took the tracked tree from 1 matching file to 15 (8 = the public hosting handle in repo URLs) → `allow:<literal>` lines.; 2026-09-22 (a) the calendar backstop's corroboration sources were events only, never the user's words; (b) the STM teaching gate covered tone/length/ack-shape but not "cue present in the user's text"; (c) the junk-entity filter had stopword sets and shape rules but no function-word class test. 2026-09-27 (a) the 09-06 `observed_at` fix covered only the per-turn regex extractor — the shutdown LLM extractor still resolved "tomorrow" against extraction time (fact filed a day late); (b) the 09-07 offer→affirm→act arm covered WRITE actions only — "yes please" to an offered email search did nothing, and follow-ups to a read-tool turn never reached the tool (`core/agentic/tool_thread.py`, `gate._prior_tool_followup`); 2026-10-08 the PR #48 completed-turn resend record was registered only in `_dispatch_storage` — doc-gen, self-note/pending-proposal and action-retry store elsewhere; `scripts/add_profile_fact.py`'s dry-run still predicted the pre-#48 supersession rule (one shared `supersedes_on_new_value` for preview and add_fact, the follow-ups batch (branch fix/oct08-followups-batch)).; 2026-10-14 the gate's head/tail incidental-hit scope (09-08 N2) covered the file arm only; computation/web/tools/memory/knowledge arms scanned the whole message (closed by DM-44).; 2026-10-15 `is_quarantined` was applied at every Chroma retrieval site and none of the corpus readers (BC-98, DM-46).
- Find: DM-15 — after fixing site A, enumerate every read AND write of the same primitive/store (`rg` the store method or the sibling naming pattern) before closing the batch; for a text-shape predicate specifically, re-run it against `" ".join(text.split())` and flag any predicate whose verdict changes.
- Closure: none structural; situation-coverage sweeps (`docs/archive/SITUATION_COVERAGE_AUDIT_20260901.md`); `is_personal_routine_question` + action-request web-trigger stand-down (probe-dump A4) closes this sibling for the two cited shapes only; round 3 closes the wrapped-text sibling with `utils/trigger_match.normalize_ws` applied ONCE at ingress (`gui/handlers.py`, CM-01 chokepoint) rather than patching each predicate — the generalized closure this class has otherwise lacked; 2026-09-12 `institution_resolver.scope_identity_terms` is the single scoping call both search-term producers make, and `_claim_sentence_eligible` is shared by both claim predicates and the annotator.
- Status: recurs — the wrapped-text instance is now closed by a chokepoint rather than a per-predicate patch, but the class's other cited siblings (privacy scrub, backup_targets, action-offer vocabulary) remain per-incident.

### BC-59 Owner-identity hardcoding
- Mechanism: name, vault path, timezone or owner few-shot embedded in generators/prompts.
- Incidents: the owner's first name + vault path literal in the notes generators (08-21); `America/Chicago` in calendar executors and tool schema (09-01); GT few-shot in committed prompts (09-01); 2026-09-11 the owner's home state and school were sent to the search provider for a weighted-voting thought experiment ("I am referring to voting"): the location backstop only knew city-anchored forms so the bare state survived, both term-producing prompts injected the school on every call, and nothing removed a school the LLM added on its own. 2026-09-12 (follow-up review F4) the new bare-state strip over-reached the other way: it removed every occurrence of the state, so for a user in Washington "Washington Post election coverage" became "Post election coverage" — a different search target. 2026-09-21 two doc-gen test fixtures carried the owner's real name and a real employer, a comment pair + a live-text fixture a third party's first name (7b77484); one capitalised occurrence remains in `knowledge/document_generator.py` (accepted-debt file, needs a re-pin).
- Find: `rg -n '<owner first name>|<vault dir name>|America/Chicago|<owner institution>' --type py --type txt -g '!tests/**' -g '!docs/**'` (take the literals from `config/config.local.yaml`); any literal in `core/prompt/`/`config/prompts/` that also appears in `config.local.yaml`; for identity that reaches a THIRD PARTY, drive each search-term producer with a fake model that returns the owner's location and school on an unrelated query and check the emitted terms — and, for every strip, also feed a proper name that starts with the owner's state or city ("<State> Post", "<State> Instruments") and check it survives.
- Closure: `utils/user_identity.py`, `utils/timezone_resolver.py`, neutral few-shots; 2026-09-12 `query_justifies_institution`/`strip_unjustified_institution` mirror the location backstop, the bare state (derived from the resolved location, institution-name spans protected) joins the location strip, and the school line is injected only when the query — or, for a referential follow-up, the bounded prior exchange — is school-logistics-shaped; follow-up: `location_resolver._proper_name_spans` protects a capitalized run that uses a location word as a modifier ("Washington Post", "New York Times") or that the user typed, never a run holding the full "City State" sequence or a state appended after a name, and reads capitalization only in terms that also have lowercase words (test: `test_location_resolver_identity_names.py`).
- Status: partial.

### BC-60 Corpus-calibrated constants shipped as universal
- Mechanism: a threshold derived from a probe on the owner's corpus is hardcoded with no re-derivation path.
- Incidents: gate 0.60/0.61, tone 0.37 backstop, escalation 3/5, budget 10000, upload bar 0.62 (GENERALIZATION audits P2).
- Find: `rg -n "calibrat|quantile|probe-|preregist" config/app_config.py utils/tone_detector.py core/escalation_tracker.py` and check a re-runnable, scheduled probe exists.
- Closure: none (deferred by both audits).
- Status: open.

### BC-61 Owner-domain-scoped vocabulary lists
- Mechanism: a list meant to generalize is built from one person's incidents (HOI4 exemplar, care-team relations, therapist-only audience markers).
- Incidents: 2026-09-15 a committed test fixture quoted a LIVE reply verbatim, medication names included — the pre-commit privacy hook (`config/privacy_terms.local.txt`) blocked the commit; fixture genericized (the shape, never the owner's vocabulary); `_SELF_MODEL_NOUNS`, `_PERSONAL_MARKER_RE`, `HEAVY_KEYWORDS` conflating personal and professional vocabulary (GENERALIZATION 09-01 P1); 2026-09-12 the 2026-08-27 academic-logistics cue list (`institution_resolver._ACADEMIC_CUE_RE`) was built from one student's drop-date turn and treated cross-domain words as school vocabulary — withdrawal (medication, troops), registration (voters), enrollment (Medicare), transcript (a court hearing) — so a medical, civic or legal query carried the owner's school into the search provider. 2026-09-21 `utils/web_search_trigger._PERSONAL_ROUTINE_NOUN_RE` (the 2026-09-10 personal-routine fix) listed the owner's medication by name beside melatonin/caffeine; found by a case-insensitive scan of master with the private term list; the noun now comes from `personal_vocabulary.category_tokens.health` (`_personal_health_terms()`, read live) — remedy pattern 1 EXTERNALIZE (7b77484). 2026-09-22 review: new graph regression examples included owner-private literals, while calendar fixtures copied a private transcript; public fixtures were replaced by synthetic equivalents retaining the failure structure.
- Find: `rg -n "_NOUNS\s*=|_KEYWORDS\s*=|_EXEMPLARS\s*=|_MARKER_RE\s*=|_CUE_RE\s*=" core/ memory/ utils/` and check for an adaptive-store sibling; for each cue word, name one non-owner domain where it means something else. For fixtures: grep staged files against `config/privacy_terms.local.txt` (the pre-commit hook does this; a live-reply fixture is the usual way it fires).
- Closure: categorized-generic rewrites; adaptive exemplar stores; 2026-09-12 `institution_resolver` split into school-logistics cues, cross-domain cues (counted only beside a school-domain anchor noun or the user's own school) and the anchor table.
- Status: partial.

## H. Tests, tooling, docs, ops

### BC-62 Tests that cannot fail
- Mechanism: `except Exception: assert True`, bare `return True/False`, `try/except: pytest.skip`.
- Incidents: 2026-08-28 vacuous double-filtering file; 2026-09-09 11 generator bodies (27 undetected corrupt cases), 31 more across 12 files, two fossils calling nonexistent methods, `debug_memory_state` crash hidden as a skip. 2026-09-19 an unconfigured `AsyncMock().return_value` is another AsyncMock, so production's plain `.sort()` made an un-awaited coroutine in `test_prompt_builder_self_report_trim` (each touched test mutated to prove it fails).
- Find: DM-08 assertion-sensitivity probe (corrupt the provider, the test must fail); `tests/unit/test_no_vacuous_assertions.py` (AST, empty allowlist); `PytestReturnNotNoneWarning`.
- Closure: the guard test; sensitivity receipt 33/33.
- Status: closed.

### BC-63 Validation not against the deployed function
- Mechanism: a test or harness checks a re-derivation, a mock, a getsource string, a hardcoded literal, a proxy metric or only the shape of the result.
- Incidents: the five Critical-Rule incidents (inverted oracle, L2-as-cosine, mocked `.intent_type`, monotone AUC, `distance` key); `test_prompt_timeout` rebuilt the gather loop (T02); getsource-only coverage of a 230-line branch (F12); hardcoded date vs live clock (F4); shape-only assertions (T12/T13); 2026-09-14 `scripts/safe_cmd.sh`'s unlock path and its BLOCKED message have been unreachable for protected paths since the script's first commit (2026-05-21) — `tests/unit/test_destructive_op_guard.py` exercises only the Python helper `utils/destructive_op_guard.unlock_allowed`, never the deployed shell wrapper, so nothing went red (the defect itself is the `set -e` singleton below). 2026-09-19 `scripts/safe_cmd.sh`: tests covered only the Python classifier, never the deployed wrapper, whose `set -e` killed it before the BLOCKED message and the unlock check — the documented unlock had never worked since 2026-05-21 (`tests/unit/test_safe_cmd_wrapper.py` drives the script); `test_process_signals` pinned the shutdown latch by source text only. 2026-09-22 review: the two-boot smoke test was excluded by the fast CI marker filter and could skip when its cache was absent. The required test job now provisions models, explicitly runs smoke and rejects empty/skipped/wrong-case receipts; it proves isolated runtime persistence, not installation or Windows packaging.
- Find: `rg -n "inspect.getsource" tests/`; helpers defined but unused in a test module; DM-08 perturbation proof.
- Closure: CLAUDE.md Critical Rule; per-test rewrites; `tests/unit/test_hybrid_semantic_score.py`.
- Status: recurs — doctrine, no static check. 2026-10-27 (PRs #111, #112, lanes SRC/SRC2): the source-text inventory is 94 test functions in 52 files; open rows went 94 → 68 (batch 1: 17 behavioural siblings in 13 files that drive the deployed functions) → 54 (batch 2: 12 siblings through `tests/unit/helpers_agentic_loop.py::run_scripted_loop`, the per-round scripted driver for the deployed `AgenticSearchController.run_agentic_search`; 29 of the 68 had needed a per-round fake controller, which that driver now supplies). Every source-text test is kept beside its sibling; each sibling was mutation-checked (23 of 23 and 16 of 16 one-line mutations killed).

### BC-64 Fixture or fake contract drift
- Mechanism: a fake replaces where the driver merges; a fixture is hand-typed to the consumer's assumption, not the producer's output.
- Incidents: 2026-09-15 `test_background_storage_receipts::TestCallSiteOrder` scanned a PINNED 1200-char window after each dispatch call ("widest site spans ~990") and went red when the agentic site grew to 1,207 chars with the personal-claim kwarg — the guarded ordering was intact; now windows to the next dispatch call (same drift as the ordered-slice guard's pinned line numbers, 09-05); `FakeCollection.update` replaced metadata (T03, hid F01); `/api/graph` fixture matched the wrong schema (T06/F09); the 09-07 pending-card fixture used a plain `.value` string, hiding the real `ActionType` enum/string mismatch found 09-10; 2026-09-10 round 3 — every regression fixture for the round-1/2 probe texts was typed as a CLEAN string (`"Cool. Managed to push today..."`), never the line-wrapped form the client actually transmits (`"...a new doc I\n  think will be helpful"`); the fixtures matched the developer's mental model of the input, not the producer's (the browser/API client's) actual output shape, so a genuinely fixed predicate still failed live.
- Find: DM-07 build fixtures through the real writer (`GraphMemory.save()`), validate fakes against `chromadb.EphemeralClient`; for text-input fixtures specifically, add the wrapped/indented form alongside the clean one (`docs/DEVELOPMENT_WORKFLOW.md` §3 fixture rule).
- Closure: corrected fakes + real-driver contract tests; 09-10 action sequence tests use real `ActionProposal` values through `PendingActionsStore`; round 3 requires every live-text fixture in `test_gate_action_offer_and_calendar_shape.py` and `test_response_planner_self_report_interpretation.py` (formerly `test_sep10_probe_dump_*.py`) to be asserted in BOTH clean and wrapped form, and the WORKFLOW fixture rule now names line-wrapping explicitly.
- Status: partial.

### BC-65 Git-state-dependent tests
- Mechanism: a test reads `git show HEAD:` and is green only while the fix is uncommitted.
- Incidents: 2026-09-07 four tests went red on push (05fd300).
- Find: `tests/unit/test_no_git_state_in_tests.py`.
- Closure: the guard + `hooks/pre-push` dirty-tree refusal.
- Status: closed.

### BC-66 Exclusion/ignore lists drift from their justification
- Mechanism: a `--ignore` added for a dated reason outlives the reason, or is copied into a second place that never follows the first.
- Incidents: 17 CI ignores stale since 2026-05 (removed 52a7fbb); the hook's `PREPUSH_FULL` carried 4 of them until 2026-09-10; `pytest.ini` has 3 still-genuine + 1 dead entry.
- Find: DM-13 rerun every ignored file under the CI marker filter; diff ignore lists across CI, hook and pytest.ini.
- Closure: `docs/TEST_LANES.md` ledger; hook aligned 09-10.
- Status: partial.

### BC-67 Resource cap miscalibrated against the selected workload
- Mechanism: a fixed memory cap wraps a selection whose composition changed; the run is SIGKILLed with no test failure.
- Incidents: 2026-09-10 `hooks/pre-push` 6 GiB vs a 10-file non-unit push (5.97 GB killed; 7.1 GB passes under 8 GiB); 2026-10-08 `personal_claim_check.timeout_s` 6.5 sat inside the check's own latency distribution — 21 of 54 log-only checks timed out at exactly 6.5 s (raised to 10.0, PR #48).
- Find: DM-14 measure peak RSS of the exact selection under `systemd-run -p MemoryMax=` whenever selection logic changes.
- Closure: none (FOLLOWUPS row 9).
- Status: open.

### BC-68 Undefined names without a lint floor
- Mechanism: `NameError`s and shadowed imports ship because nothing checks.
- Incidents: 2026-08-28 `launch.py` logger ×14, `core/prompt.py` shadowed imports.
- Find: DM-22 ruff bug-rule floor in `pyproject.toml`, run in CI and pre-push.
- Closure: the floor.
- Status: closed for the rules in the floor.

### BC-69 Silent ops failures
- Mechanism: a background job exits 0 or logs at an unwatched level while dead.
- Incidents: Backblaze dead 46 days; daily-notes timer failing 7.5 months (452 tracebacks, exit 0); wiki FAISS index unmounted; People API 403; OpenRouter credits out mid-session (RETRO §3.15). 2026-09-19 `configure_logging()` renamed a LIVE instance's `daemon_debug.log` on every refused second launch (rotation at import, single-instance lock ~700 lines later), leaving the running Daemon appending to an archive name; `get_codebase_changes` ran four blocking git `subprocess.run` calls on the event loop per prompt build; a swallowing `except` turned an AttributeError into a silent empty wiki result during the same batch. 2026-09-21 the private-term scan had not run for ANY commit made in a lane clone since 2026-09-13 (PRs #8–#27): `git clone` copies neither `.git/hooks` nor the gitignored list; seven listed-term occurrences reached the public master. Closure: fail-closed hook, commit runners refuse without both hooks + the list, pre-push refuses without an installed pre-commit hook; 2026-10-08 pdfminer DEBUG output was 860K of 914K debug-log lines, burying every other signal (noisy third-party loggers floored at WARNING, PR #48).
- Find: `grep -c Traceback logs/*.log` trended; remote object counts, not exit codes; `get_runtime_action_health()`. DM-35 = `tests/unit/test_silent_swallow_guard.py` (ceiling on swallow handlers without a `# degrades:` marker).
- Closure: per-item (OnFailure alert, prune-on-success, explicit disabled state).
- Status: partial — 2026-10-27 (PRs #111, #112): every broad `except` in the gated dirs now names what it degrades with a `# degrades: <loss>` marker, and `tests/unit/test_silent_swallow_guard.py` (DM-35) is at ceiling `MAX_UNMARKED_SWALLOWS = 0` (207 → 100 → 0). Ten swallows that hid real lost work (calendar read-cache invalidation, schedule-fact supersession, expansion-cache notify, unreadable stored proposals, turn-telemetry writes, narrative staleness flag, three profile-read resolvers, the literature oracle's credit read) log at WARNING with a greppable tag instead. The 95 accepted-debt-file markers are comment-only and were re-pinned with a mechanical comment-only check. Not covered: the ops-failure half of the mechanism (a dead background job) stays per-item.

### BC-70 Log, comment or severity misdescribes the control flow
- Mechanism: a log says "skipping" but the code falls through; a degradation logs at DEBUG; an idempotent outcome logs ERROR.
- Incidents: "skipping wiki" fell through to the live API (F26); pattern-preemption crash at DEBUG "how the arbiter stayed dead" (F7/F22); absent FAISS index at ERROR, E2B 404 at ERROR (CODEX 09-03); 2026-09-14 `knowledge/obsidian_manager.py` logs vault-embedding progress when `embedded_files % 50 == 0`, a counter an update-only sync never advances, so "Embedded 0/810 files..." printed once per updated note (34 times); 2026-09-19 an AttributeError raised inside a swallowing except in `_get_wiki_snippet_cached` surfaced only as a test's "called 0 times"; 472 swallow-shaped handlers in app code, 8 documented.; 2026-09-22 `[ACTIVE FEATURES]` prints "Could not check this turn: semantic" every turn for a process-wide disabled state (FAISS index on the unmounted T9; `semantic_search.search()` retries `load()` per call → `unavailable("index_not_loaded")`); `query_checker.py` logs `LLM heavy topic classification failed: ` with an empty message. Open (FOLLOWUPS); 2026-10-08 `add_profile_fact.py`'s dry-run printed "--apply will SUPERSEDE it" for multi-valued relations that add_fact no longer supersedes (the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: `rg -n "skip|checked first|never|always"` near a branch and read the next lines; `rg -n "logger.debug"` in gate/trigger except blocks. DM-35 = `tests/unit/test_silent_swallow_guard.py` (ceiling on swallow handlers without a `# degrades:` marker).
- Closure: per-site.
- Status: partial — 2026-10-27 (PRs #111, #112): the "degradation logs at DEBUG" half is gated by DM-35 at ceiling 0 (every silent swallow is marked or logs at WARNING); the one diagnostic `print(` (`model_manager.truncate_prompt`) now logs at WARNING; the other 169 `print(` sites are console output by design (ruff T201 stays on with the grandfathered ignores grouped by reason). Skip-vs-fall-through and idempotent-at-ERROR logs remain per-site.

### BC-71 Documentation and tool self-description drift
- Mechanism: prose (README, ledgers, workflow docs, hook headers, docstrings, CLAUDE.md) asserts a state the code no longer has; runners assume tree state they never verified.
- Incidents: 2026-09-10 audit — 27 verified mismatches: TEST_LANES described retired CI ignores as "mid-edit"; README launch port 7860 (FastAPI 8000), `pytest.ini` marker claim, stale counts, escalation "budget" claim, `gitleaks protect` command; hook header vs body; AGENT_SAFETY manifest omitted `data/backups/`; a runner `git add`ed gitignored files and would have aborted mid-way; Docker compose targets a port nothing listens on; CLAUDE.md claimed all `--apply` scripts had the daemon guard when one did not (09-05). 2026-09-21 README's hook section still described `PREPUSH_FULL` (removed 09-13) and an optional install; TEST_LANES §4 still said "until the hook is changed"; found only because the owner asked whether docs had moved with the code. 2026-09-22 review: stale workflow hook instructions, historical lane STATE blocks and a proposed detector described beside completed fixes overstated readiness; the combined repair handoff distinguishes implementation, verification and owner deployment.
- Find: DM-12 — three read-only auditors, one per doc slice, every claim checked against the file it describes, output only verified mismatches with file:line.
- Closure: CM-13 docs move with code (§3a); doc audit at batch boundaries; `scripts/generate_doc_metrics.py` for counts.
- Status: partial — no automated claim checker; counts regenerate, prose does not.

### BC-72 Unobservable decision (no receipt in telemetry or debug)
- Mechanism: a routing/verification decision is made inside a function and dies there; nothing in `turn_records.jsonl` or the debug record says what was decided or why, so the defect is found only when the owner pastes a dump.
- Incidents: gate reason invisible until 09-02; `tone_trigger` absent until 07-25 (the latch went unmeasured for weeks); grounding failures labeled `complete` (09-10); web-trigger decision has no field at all (09-10); 2026-09-12 the `web_trigger_*` fields added on 09-10 record the GATHERER's verdict even when the GATE's separate verdict routed the turn — five 2026-09-11 turns are recorded `should_search=False` while an agentic web search actually ran, so the receipt contradicted the behaviour, and no field carried the credit budget that explained six "triggered, 0 results" turns; 2026-10-08 the silent agentic retry inside enhanced mode recorded `tool_calls: []` though tools ran (receipts attached; the trigger's unparseable-vs-unavailable split also lands in telemetry, the follow-ups batch (branch fix/oct08-followups-batch)).
- Find: for each decision function, does its verdict + source + reason reach `_last_turn_signals`/the debug record? DM-26 rollups exist only for fields that exist. 2026-09-15: a receipt that EXISTS but folds N distinct failure causes into one label (`personal_claim_reason=invalid_json` for thirteen validator conditions) is the same class — the first live turn failed and nothing said which check tripped; now `invalid_json` (unparseable) vs `invalid_verdict` (no usable claim) plus dropped/demoted counts and a debug line of the constant-string drop reasons.
- Closure: CM-12 receipts (`gate_reason`, `tone_trigger`, `grounding_status`, `answer_call`, timings); `web_trigger_*`, result count and error fields added 09-10; `web_budget_remaining` added 09-12 so a "triggered, 0 results" row is distinguishable from a search that ran. Still open for the divergence half: the receipt records the GATHERER's verdict, and only the credit/toggle resolution (which makes the two agree) keeps it honest — nothing asserts that the recorded decision is the one that routed the turn. 2026-09-12 (evening, adversarial review F4): `web_evidence` (requested / blocked / acquired / fetched), built at delivery from the gate decision, the gatherer receipt and THIS turn's loop rounds, is on the turn record for both answer routes; `web_budget_remaining` is the budget frozen at the decision rather than a later limiter reading; and the agentic controller names `_last_session` at session creation — it had been set only after a successful synthesis, so an error-fallback turn's provenance, grounding source and receipt read the PREVIOUS turn's rounds.
- Status: partial.

## I. New mechanisms (2026-09-10 probe-dump)

Two mechanisms from the 2026-09-10 evening probe-dump handoff did not match any
of the 72 classes above closely enough to file as an incident; both are judged
genuinely new — distinct failure points from their nearest relatives (BC-51's
downstream embellishment, and BC-04/06/07/15's anchor/over-fire/override/
vocabulary mechanisms) — and are added here rather than stretched into an
existing entry. A third, from the same handoff's round-3 retest, is added
below for the same reason (BC-75).

### BC-73 Ambiguous short-form token expanded to an unstated referent via background context
- Mechanism: an LLM-driven interpretation stage (STM/coreference/short-term-memory analysis) resolves an ambiguous abbreviation or elliptical noun to a SPECIFIC referent found elsewhere in background context — an older mention, an unrelated topic — rather than leaving it unresolved; the guess then rides unchecked into a planner or response as if the user had said it. Distinct from BC-51 (a downstream stage embellishes a stated fact with unstated detail): here the referent itself is substituted at the resolution step, before any planning happens, and can poison every consumer that reads the resolved value, not just one planner's key points.
- Incidents: 2026-09-10 "Cool. Managed to push today and there is a new doc I think will be helpful" — the STM analyzer expanded "doc" to "doctor" by drawing on an unrelated earlier TEMPORAL GROUNDING mention (a psychiatrist reference), and the planner's three key points (all about a new doctor) survived `unsupported_key_points` because "doctor" appeared in the digest, not because the query or exchange supported it; the reply answered about a psychiatrist instead of addressing the actual document (probe-dump handoff T3); 2026-09-10 round 3 retest — the SAME "doc"→"doctor" expansion survived `unsupported_key_points` a second time because the round-1/2 closure checked the plan's `key_points` field only: the LLM's `key_points` came back empty ("Cover: (none)"), but its `strategy` field ("Acknowledge the user's progress and express support for their new doctor.") carried the identical unsupported referent, unchecked because no sibling field of the SAME planner output was ever covered.
- Find: DM-27 corpus-replay planner canary — run the deployed `ResponsePlanner`/STM stage over recorded turns from `logs/turn_records.jsonl` and flag any resolved topic/key-point head noun absent from BOTH the current query and the immediately preceding exchange; `(proposed)`; for a structured multi-field model output specifically, check that an embellishment guard fixed for one field is applied to every sibling field of the same schema, not just the one where the incident was first observed (a BC-58 sibling check).
- Closure: `stm_analyzer.abbreviation_expansion_conflicts` (a query token of ≤4 letters that is a strict prefix of a longer STM-resolved token absent from the query + recent window is flagged and the resolved-state line dropped) + `ResponsePlanner.unsupported_key_points` requiring the query/last-exchange, not the digest alone, to support a key point's head noun (probe-dump B4/B5); round 3 factors the same head-noun/prefix-expansion check into `ResponsePlanner._statement_unsupported` and applies it to `strategy` and every `avoid` line too, discarding the whole plan (rather than injecting an empty "Cover: (none)" plus a leaked strategy sentence) when nothing survives (probe-dump B12).
- Status: partial — the doc→doctor shape is now closed across ALL of a plan's text fields (key_points, strategy, avoid), not just key_points; the general "confident wrong-referent expansion" pattern has no standing detector until DM-27 runs across recorded turns, and other structured-output schemas in the codebase have not been checked for the same per-field coverage gap.

### BC-74 Broad continuation/affirmation arm outranks a narrower, self-sufficient explicit-request arm (arm precedence)
- Mechanism: when a continuation/affirmation arm (matches short go-ahead phrasing after a prior offer) is evaluated before, or matches more permissively than, an explicit-new-request arm on the same text, a long, fully-specified imperative gets classified as "affirming the prior offer" instead of "a new request in its own right" — the forced type then comes from the PRIOR turn's offer, not the current message. Distinct from BC-15 (a vocabulary/schema/enum the model is taught has no expressible parser match) and BC-07 (a probabilistic LLM verdict overrides an already-computed deterministic route): here both competing arms are deterministic and each individually fires correctly on its own trigger text, but no precedence rule prefers the narrower, more specific arm over the broader one when both match.
- Incidents: 2026-09-10 a 17-word explicit calendar-creation imperative ("put a recurring calendar event on my google calendar for the MGT study group, Tuesdays at 3, through Dec 4") was classified by `registry.is_offer_affirmation` as an affirmation of the prior turn's calendar offer rather than parsed as its own explicit request — the resulting action type was right only by coincidence, since a differently-typed prior offer (e.g. an unbacked email-send narration) would have forced the wrong action on the same explicit text (probe-dump handoff T6/probe 2).
- Find: for every offer/continuation-affirmation arm, check whether it runs before an explicit-action/explicit-request detector on the SAME text, and whether it is capped to a terse go-ahead shape (short, no object noun of its own) rather than any text that merely doesn't contradict the offer; `(proposed)` as a standing detector.
- Closure: `core/agentic/gate.py` runs `detect_action_intent(user_text)` BEFORE `_prior_turn_offer_action`; `registry.is_offer_affirmation` returns False when `detect_action_intent` matches the current text or the head clause exceeds a terse-go-ahead word count with an object noun of its own (probe-dump A1).
- Status: partial — the calendar-offer vs. explicit-action pair is closed; other continuation arms (note-save, retry-after-failure, thread-resolution) have not been checked for the same precedence gap.

### BC-75 Self-authored artifact laundered into evidence via a persistent store
- Mechanism: an LLM's own unverified narration or claim, made in the course of answering the current turn, is persisted through a tool call into a store that a LATER turn's context-assembly step reads back and renders as trusted background — with no attribution or verification tag distinguishing "the model said this" from "the user said this" or "this was checked." The model then treats its own earlier, uncorroborated assertion as independently-established fact, compounding a single hallucination into a recurring, self-reinforcing false context across turns. Distinct from BC-48 (a single-turn confabulated completion claim, contained to that turn's reply text) because the false claim here escapes the turn boundary through a WRITE path with no provenance concept, and distinct from BC-28 (a derived signal like tone level feeding back into its own future scoring) because what re-enters is free-text natural-language content read by the model, not a scored/derived value.
- Incidents: 2026-09-15 the 16:46 confabulation ("reworked the resume … uploaded it") re-entered through TWO stores: the 18:28 reply re-cited it as fact ("You got the resume uploaded today" — its only source was Daemon's own prior reply now in [RECENT CONVERSATION]), and the 19:16 TEMPORAL GROUNDING narrative absorbed "uploaded resume on September 15" via the daily note; a separate un-marked probe turn minted a `frustration` profile fact the narrative also absorbed (purged 20:15). The personal-claim receipt + read-time marker (d0232a5…e82773e) is the write/read tag this class lacked, but it only fires on CHECKED receipts, so pre-fix narrative text persists until a daily note contradicts it; 2026-09-10 round 3, T1 — a note-save request ("jot down a note for this session: TA sessions are Saturdays at 11 CT,") routed correctly to `create_daemon_note`, but the SAME reply also asserted an unbacked calendar-state claim ("the recurring Saturday 11:00 AM CT calendar event … is already in place from earlier today"); the persisted note in `daemon_notes/ta-sessions-schedule-2026-09-10.md` was not limited to the user's stated content, and the following turn's [DAEMON SELF-NOTES] section fed the false claim back as apparent established fact ("A recurring calendar event was already created earlier today") — a contamination loop that will keep re-asserting itself on every future turn that surfaces this note until it is deleted (owner action pending; see this handoff's Owner section).; 2026-09-22 the false calendar notice (machinery output, not the model's narration) was stored with the reply and re-entered the next prompt in [RECENT CONVERSATION] and [LAST EXCHANGE FOR CONTEXT] as the assistant's words. Closed at render: `strip_delivery_notices` before re-annotation (see BC-91).; 2026-10-13/14 the same mechanism through [RECENT CONVERSATION] with the personal-claim marker present but non-specific (BC-97): a wrong due date was re-cited four times, including after the user's correction.
- Find: DM-28 — for every tool/generator that persists model-authored text into a store later re-rendered into a prompt (daemon self-notes, synthesis results, narrative/daily notes, proposal descriptions), check whether the WRITE path can distinguish and strip content the model itself asserted (as opposed to content it is merely recording on the user's behalf) from what it persists, and whether the READ/render path labels provenance the way `core/insight/provenance.py`'s "assistant-inferred" marker convention already does for insight-mode evidence — a convention this write path did not use.
- Closure: round-3 A14 — the note-save write path persists only the user's stated content (the text after the note cue/colon), stripping model-authored elaboration before the `create_daemon_note` call; a note whose body itself trips `claims_calendar_state`/`detect_completion_claims` is rendered in [DAEMON SELF-NOTES] with an appended "[unverified action claim]" marker, borrowing the insight-mode provenance-labeling convention rather than inventing a bespoke one.
- Status: open — the note-save path is guarded; the other model-output-persisting paths named in Find (synthesis results, narrative/daily-note generation, proposal descriptions) have not been swept for the same write-time attribution gap.

## J. Process (how the catalog's own fixes are made)

Not a failure mechanism in the running system — a pattern in HOW this project's
fixes are made, observed across enough dated batches to name. Filed separately
from A–I because it audits the remedy, not the defect.

### BC-76 Closure by phrase-append (narrow remedy pattern)
- Mechanism: a vocabulary/coverage miss (a phrase the model uses that a parser doesn't recognize, a keyword a matcher lacks) is closed by literally appending one more phrase/keyword to the existing regex or list, rather than adopting one of this project's own generalized remedies (a chokepoint module, a categorized-generic vocabulary with per-user anchors, or a seeds+learned/auto-promoted channel). The fix pattern itself — not any single incident — is what recurs: the next unseen phrasing of the SAME underlying vocabulary family reopens the class a batch or two later.
- Incidents: 2026-08-15 the tone-veto no_search teacher gained one exemplar phrase after "look it up" was missed, then needed a second narrowing pass 2026-08-15 for a poisoned pair; 2026-08-27 institution/action-claim regexes grew phrase by phrase per incident rather than through a resolver; 2026-09-07 calendar offer/retry vocabulary (`is_offer_affirmation`, `is_action_retry_request`, `claims_pending_card`) grew phrase by phrase across two same-day rounds; 2026-09-10 round 3 the SAME three functions (`claims_pending_card`, `claims_calendar_state`, plus a new `is_failure_report`) grew again by literal phrase addition ("card should be up", "already in place", "yes it failed") rather than a generalized mechanism — the fourth dated batch to widen this exact vocabulary family by appending phrases; 2026-09-12 (evening) the same family over-fired on ordinary English and a news quote, and the plan's proposed fix was a keyword anchor that its own counterexample ("Congress would need to approve it") still passed — the adversarial review sent it back, and the family was closed STRUCTURALLY instead of by a ninth exclusion. 2026-09-21 two returns: the 09-10 `it'?s\s+queued` append (above), and `_slug_supports_*` needing each model generation appended to four substring lists ("gpt-5" ∌ gpt-6; "deepseek" ⇒ no vision) — a registered slug is now answered from its row (a9d720b).
- Find: `grep -n 'gained\|added.*exemplar\|widen\|extended.*regex\|new phrase' CLAUDE_CHANGELOG.md` grouped by the function/list touched; a function or list edited in three or more dated batches for "one more phrase" each time is the signature — cross-reference against `docs/archive/GENERALIZATION_AUDIT_20260901.md`'s "Remedy patterns" to see whether a generalized alternative already exists elsewhere in the codebase for the same shape of problem.
- Closure: none structural — `docs/archive/GENERALIZATION_AUDIT_20260901.md` §"Remedy patterns" names four alternatives this project already uses successfully for OTHER vocabulary families (SEEDS+LEARNED: `adaptive_exemplars`; AUTO-PROMOTE/DERIVE: `learned_relations`; CALIBRATE-ON-DATA: probe scripts; CATEGORIZED-GENERIC+ANCHORS: `terms_are_private_sphere_generic`); adopting one of these for a repeatedly-patched vocabulary family, instead of the next phrase-append, is the closure — judged per family by a human/frontier reviewer, not automatable from the Find grep alone.
- Status: open — a process observation tracked so an audit can flag "this is the Nth phrase-append to the same function" as a signal to escalate to a generalized mechanism, rather than filing a tenth incident line under whatever failure-mechanism class the symptom happens to match.

## K. New mechanisms (2026-09-14 session)

Four mechanisms from a 2026-09-14 session (a notes-sync false failure, a
pre-landing review of an uncommitted launch-auth batch, and a reproduction of
a guard-script defect) matched none of the 78 classes above closely enough to
file as incidents. BC-80 is the inverse of BC-47 — a success shown as a
failure because the outcome's only channel is the initiating request — not
BC-45's shown-versus-stored text or BC-40's cancellation. BC-81 duplicates an
already-loaded resource, which is neither BC-11 (a live setting not reaching a
built consumer) nor BC-41 (acquisition before it is needed). BC-82 is a
coverage gap between committed defaults and the deployed local override,
distinct from BC-12's unreachable key. BC-83 is the isolation defeat itself:
BC-37 records the write consequence against the live Daemon's stores, not a
probe that silently executes live code. BC-79 is deliberately unassigned: two
unlanded proposals claim it (the held non-reentrant-lock patch in
`docs/execution/codex_20260913/` and the import-hygiene plan); it goes to the
earlier claim, the lock class, when that lands, and later proposals take the
next free number at their own merge.

### BC-80 Long operation's outcome delivered only on the request that started it
- Mechanism: an API route runs seconds-to-minutes work inside the HTTP request and reports the result only in that response; when the client connection drops (a backgrounded or sleeping browser tab, a network blip) the work still completes, but the SPA's fetch rejects, the UI reports failure, and no status endpoint lets a reloaded page read the real outcome — a success shown as a failure.
- Incidents: 2026-09-14 10:05 `POST /api/sync-notes` (`api/routes/system.py`): the server finished 2 new + 34 updated notes with 0 errors in 25.4 s while the SPA showed "Notes sync failed"; uvicorn 0.38 skips the access-log line when the client has already disconnected (`protocols/http/httptools_impl.py` `send()`), no access line followed completion, and the next requests were a page reload. 2026-09-16 (second occurrence, same route): the owner synced notes, the terminal showed success and the GUI showed the failure card again. Same shape, not yet observed failing: the curation routes through `_run_operation` (`api/routes/curation.py`) handle a server-side wait timeout (504 "still running") but not a dropped client, and the curation page titles any fetch rejection "… failed". 2026-09-19 the Curation page's three catch sites titled any fetch rejection '<verb> failed' although the worker outlives the request — now `HttpStatusError(detail)` vs lost response (`describeCurationFailure`, queue re-read).
- Find: `rg -n "asyncio.to_thread|run_in_executor" api/routes`; for each route, does it return only after the work finishes, and can the SPA re-read the outcome from a status endpoint? Then read the SPA `catch` blocks that title a notification "… failed" on a fetch rejection.
- Closure: for sync-notes (2026-09-16): the work runs on a worker thread that outlives the request and records its outcome in `api.state.NotesSyncState` (single-flight `try_start`, `finish` keyed by task_id, `snapshot` with `server_time`); `POST /api/sync-notes` returns at once, `GET /api/sync-notes/status` reads the retained outcome, and the SPA's `startNotesSyncAndPoll` never re-POSTs on a lost response, polls through transport drops, shows the red card only on a server `failed` status, and re-reads the state on mount (`web/src/api/client.ts`, `web/src/App.tsx`). Tests: `tests/unit/test_api_misc.py::TestSyncNotes` (start/status/single-flight/last-result/start-failure), `web/src/api/notesSync.test.ts`. The curation routes keep the request-bound shape.
- Status: partial — sync-notes and the curation page are closed; any new long-running route needs the same retained-state or lost-response treatment (no static check).

### BC-81 Private instance of a process-wide heavyweight resource
- Mechanism: a component constructs its own `MultiCollectionChromaStore` (and with it its own embedder), or a manager that lazily builds one, instead of receiving the live instance the orchestrator already holds; every copy repeats the load (GPU memory, time) and keeps in-memory state (opened collections) the live instance never sees.
- Incidents: 2026-09-14 10:05:36 the sync route's bare `ObsidianManager()` (`api/routes/system.py`) lazily built a second store inside the running Daemon and logged a fresh `[Chroma] Embedder BAAI/bge-small-en-v1.5 on device=cuda` load, although the constructor accepts the live store (`ObsidianManager(chroma_store=...)`) and no caller passes it. 2026-09-16: the same route built a second store again on the recurrence (see BC-80); `gui/launch.py` notes button had the same bare constructor. 2026-09-19 CONFIRMED live: `core/prompt/context_gatherer.py` built `ObsidianManager()`, `ReferenceDocsManager()` and `WebSearchManager()`→`WebSearchCache()` with no store — `[Chroma] Embedder … on device=cuda` logged four times per process; fixed by `_live_chroma_store()` injection (`tests/unit/test_gatherer_shares_live_store.py` drives the real lazy properties; every earlier test set the private attribute to a mock).
- Find: `rg -n "MultiCollectionChromaStore\(|ObsidianManager\(\)" --glob '*.py' --glob '!tests/**' --glob '!scripts/**'` (18 hits on 2026-09-14), minus separate-process entry points (`main.py` CLI modes, `agent_branch/`); in-process candidates to confirm one by one: `api/routes/system.py`, `gui/launch.py` (notes button), `core/prompt/context_gatherer.py` → `knowledge/obsidian_manager.py`, `knowledge/reference_docs_manager.py`, `knowledge/web_search_manager.py`, `knowledge/git_memory_loader.py`, `memory/hybrid_retriever.py` (fallback when no store is passed).
- Closure: per-site injection. 2026-09-16: `api/routes/system.py` (worker) and `gui/launch.py` (notes button) pass `orchestrator.memory_system.chroma_store` and fail the sync when it is unavailable instead of building a private store (`tests/unit/test_api_misc.py::TestSyncNotes::test_missing_live_store_fails_instead_of_building_a_private_one`). No scanner.
- Status: partial — notes-sync (09-16) and the context gatherer's three managers (09-19) are closed; `HybridRetriever` and `GitMemoryLoader` fallbacks verified unreachable from the serving process; open candidate `core/prompt/proposal_filter.py` builds an uncached MiniLM `SentenceTransformer` per call. No static check: a manager's own lazy fallback stays legitimate for CLI/scripts.

### BC-82 Change validated only under the committed default configuration
- Mechanism: a change is designed and tested against `config.yaml` defaults and fixtures that mirror them, while the owner's deployment runs a `config.local.yaml` override that takes a different code path; the change breaks the real deployment while every test stays green.
- Incidents: 2026-09-14 (caught before landing) an uncommitted launch-auth batch rejected every non-loopback `Host` with 400 "invalid host", while the owner's deployment binds the API to a non-loopback remote-access address through the `config.local.yaml` `api.host` override — after landing, every request including `GET /` would have failed. The batch had scoped the non-loopback bind out as a known limitation without checking the live override; a host allowance was requested before landing. 2026-09-20 `DocumentGenerator._index_path()`'s `relative_to(repo_root)` assumed `document.output_dir` is always under the repo root — true only under the committed default — so a test sandbox override (or a `config.local.yaml` override pointing generated-document output outside the repo) raised `ValueError` AFTER the document file was already written, silently orphaning it from the index (fixed: absolute-path fallback when the relative computation fails). 2026-09-21 `reasoning:{enabled:false}` (the 09-06 agentic fix, validated on kimi-3/deepseek) is refused with HTTP 400 by claude-fable-5, registered since June; nobody had run an agentic turn on it.
- Find: `(proposed)` for each config constant a change's modules read, check whether `config/config.local.yaml` overrides that key (read it locally; never copy its values into a committed file); every overlap needs a test that runs with the override's shape.
- Closure: none — a reviewer question ("does the owner's local override change this path?") until a check exists.
- Status: open — one incident, filed as a class rather than a singleton because a planned multi-user beta multiplies deployments with different overrides.

### BC-83 Sandbox or probe resolves live code or live paths through the inherited environment
- Mechanism: a probe, sandbox or throwaway clone inherits the agent shell's environment and runs or writes the live thing while appearing isolated — `PYTHONPATH` pointing at the guard directory whose `usercustomize.py` pre-imports the live `utils` package into every interpreter, or config defaults that resolve store paths — so the result looks valid and is not.
- Incidents: 2026-09-14 a sandbox reproduction of the `scripts/safe_cmd.sh` defect put a stub `utils/shell_cmd_guard.py` in a scratch repository; the pre-imported live `utils` package won, the real classifier judged the scratch target safe, and the "blocked" command deleted the scratch file (caught only because the run checked the file afterwards; no real data involved). 2026-09-13 generalization-plan probes wrote the clone's gitignored `data/adaptive_exemplars.json` through default store paths (live store verified untouched; the probes were then sandboxed). 2026-09-14 an import-plan review found the same preload active for every plain `python` in a clone — the login shell sources `scripts/activate_guards.sh`, and `hooks/pre-push` calls plain `python` — so `utils.safe_json.__file__` resolved into the live checkout from a clone root, and a push from any clone runs the hook's test passes against the live checkout's `utils/*` mixed with the clone's other packages (GitHub CI unaffected: no `PYTHONPATH`). 2026-09-21 `hooks/pre-push` (plain `python` + the login PYTHONPATH → the live repo's `utils` in a clone's run), `scripts/verify_model_capabilities_live.py` (imported the live repo's `models` from a clone) (8fdcffc, a9d720b).
- Find: in a probe, print `module.__file__` for the module under test and assert it is inside the sandbox; `python -c "import sys; print('utils' in sys.modules)"` shows the preload. `python -s` and `python -I` both stop it (verified 2026-09-14), as does `env -u PYTHONPATH`.
- Closure: none — CM-11 isolation covers store paths only for code that honours `DAEMON_TEST_MODE`; "probes run `python -s` and assert `__file__`" is not yet adopted, and `hooks/pre-push` still calls plain `python` (interim manual workaround for a push from a clone: `env -u PYTHONPATH git push`).
- Status: open.

### BC-84 One invalid element discards a whole multi-item verdict
- Mechanism: a validator over a multi-item model output (claims, phases, events, proposals) raises on the first bad element, so one imprecise quote or one malformed row turns N-1 valid verdicts into a single "failed" — a fail-closed check becomes data-blind, and in shadow mode it produces no measurement at all. The safe shape is per-item: drop the bad element, count it in the receipt, and let a lost element only move a verdict in the conservative direction (evidence dropped → less supported, never more).
- Incidents: 2026-09-06 the insight planner's string `"null"` survived freeze and killed the WHOLE pattern channel (closed per-phase, filed under BC-57 for the sentinel half); 2026-09-15 the first live personal-claim audit returned `failed/invalid_json` although an offline replay of the same prompt validated and caught the recurring "resume uploaded" confabulation — `_validate_claims` raised on any one of thirteen conditions across six claims.
- Find: grep validators for `raise` inside a `for item in payload[...]` loop; a receipt with a single failure reason and no per-item counts; a shadow-mode feature whose rows are mostly `failed`.
- Closure: `core/personal_claim_check._validate_claims` is per-claim (drop + count + demote-only) with `dropped_claim_count`/`dropped_evidence_count`/`demoted_count` on the receipt; `core/insight/coordinator` per-phase drop. No shared helper yet; other multi-item validators (calendar `events[]` — deliberately atomic, actions must not half-create) are exempt by design and should say so.
- Status: partial.

### BC-85 Verbatim-span contract with a paraphrasing model
- Mechanism: a mechanical check requires the model to quote a span of some text CHARACTER-EXACTLY (a claim from the draft, a quote from a source) and gates on `text in response`; the model reworded it, normalized a quote mark, or restated a different text entirely, so a correct semantic verdict is silently discarded — and because the check is fail-open, the discard looks like "nothing to flag". The instruction "copy exactly" does not fix it (BC-46: a prompt instruction loses to the model prior).
- Incidents: 2026-08-29 the grounding integrator could not splice corrections because the verifier's `claim` was reworded (`build_integrated_fallback` → `_locate_claim_sentence` with 0.8 content-token overlap); 2026-09-15 the personal-claim checker dropped 3/3 then 2/2 claims as "not an exact response span" on consecutive live turns (gpt-4o-mini: "User has a cover letter waiting for a fresher brain tomorrow." for "Tomorrow's got the cover letter waiting for a fresher brain.") — every audit read `failed` while an offline replay validated.
- Find: `rg -n "in response\b|not in response|in draft|in text\b" core/ | rg -i "claim|quote|span"` at any site that consumes model JSON; a shadow feature whose receipts are mostly `dropped`/`invalid`; replay the live prompt with a spy on the raw output and diff each returned span against the source text.
- Closure: ONE locator (`core/grounding_check._sentence_chunks` + `_locate_claim_sentence`: exact word-bounded containment, else the single sentence whose content tokens cover ≥0.8 of the claim's; ambiguous → not located, never guessed), consumed by the grounding integrator and the personal-claim checker (2026-09-15); a relocated claim's text BECOMES the exact source sentence so any downstream splice/omit stays exact. Source-side quotes (`evidence[].quote`) still require exact containment — a wrong quote only drops the reference, which moves a verdict toward insufficient (BC-84 direction). No scanner.
- Status: partial — two consumers share the locator; any new "quote it exactly" contract must adopt it rather than a bare substring test.

## L. New mechanisms (2026-09-16 import-hygiene session)

### BC-86 Undocumented function-body import (load-bearing placement indistinguishable from an accident)
- Mechanism: an `import` sits inside a function body with no recorded reason. Sometimes the placement is a contract — it breaks a cycle, keeps a test's `sys.modules`/attribute patch visible, reads a setting live, defers a heavy load, tolerates a missing optional dependency, or (for `import main`) avoids a second module instance — and sometimes it is an accident of LLM-driven editing. Nothing in the source distinguishes the two, so a later "hoist" silently breaks the contract and a later "make it lazy" hides a dependency: a broken import fails mid-conversation instead of at startup, and the module is read from disk after the working tree may have moved (branch switch under a live Daemon). BC-11 is the frozen-`from` sibling on the module-level side.
- Incidents: 2026-08-28 the import untangle found 82 function-body imports with no reason and `import torch` at `config/app_config.py` module level (~1.25 s on every script/test), so the four-case doctrine was written but no guard (CHANGELOG 08-28); 2026-09-13/14 the inventory (`~/daemon_checkpoints/import_hygiene/`) counted 1,221 function-body imports in app code with 55 markers (3 outside any vocabulary), 36 `config.app_config` imports placed inside `except ImportError` handlers whose documented fallback depends on that placement, nine `sys.modules`-substitution tests (`tests/test_thread_surfacing.py:348`, `tests/unit/test_sep09_latency_metrics.py (now `test_turn_telemetry_latency_metrics.py`):170-176`) that pass only because their consumers happen to import at call time, and `import main` in `gui/handlers.py`/`api/app.py` that must stay call-time because `main.py:802-803` aliases `sys.modules["main"]` (the 2026-08-22 double-shutdown fix) — none marked (PLAN_20260914_import_hygiene_v2.md §2, Appendix B.7); 2026-09-16 the guard's first run: 1,193 unmarked in the gated packages, 289 in `scripts/`.
- Find: DM-32 — `tests/unit/test_import_hygiene_guard.py` (self-contained AST scan, prints per-file counts under `-s`); the full inventory with recommended actions is the plan's tool (`--disagreements` lists markers the graph analysis cannot confirm).
- Closure: CLAUDE.md import doctrine (five cases, closed reason vocabulary `startup-cost`, `import-side-effect`, `cycle`, `live-config`, `layering`, `patch-point`, `optional-dependency`, `platform`, comma-separated) + the guard as a CEILING RATCHET (`MAX_UNMARKED`/`MAX_INVALID` lowered by every hygiene batch, never raised; a second test fails when a batch leaves the ceiling slack) — CM-02; the plan's Phase 6 flips it to a content-anchored allowlist at zero.
- Status: partial — the ratchet fails on net growth, not on every new unmarked import inside a batch that also removes some; `closed` when the allowlist gate lands.

### BC-87 gather(return_exceptions=True) results admit BaseException into typed code
- Mechanism: `asyncio.gather(..., return_exceptions=True)` puts a cancelled child's `CancelledError` (a `BaseException`, not an `Exception`) into the results list; `isinstance(x, Exception)` / `x is not None` filters and tuple-unpacks admit it into typed code.
- Incidents: 2026-09-16 typecheck triage → PR #14 seven sites; 2026-09-19 six more + the URL-fetch round-summary sibling that the plan missed and an end-to-end test caught; chroma `query_multiple_collections` unpacked every slot before its check.
- Find: DM-33 = `tests/unit/test_gather_results_guard.py` + `rg -n "return_exceptions=True" -A6 core memory knowledge gui utils api`
- Closure: `utils/async_results.py` (`classify_gather_results` / `partition_gather_results`, caller cancellation re-raised) as the single decision (CM-01 chokepoint) + the guard with a content-anchored allowlist (CM-02).
- Status: partial — five sites remain in three accepted-debt files (`memory/shutdown_processor.py` ×3, `knowledge/web_search_manager.py`, `knowledge/document_generator.py` — the last three found by the guard's first run, log-only/positive-type-check shapes), allowlisted in the guard with reasons; closed when they move.

### BC-88 Setting read straight from the environment, outside the config pipeline
- Mechanism: application code reads a setting via `os.getenv`/`os.environ.get`/`os.environ[NAME]` directly, outside `config/` — bypassing `config.yaml`, `config.local.yaml`, schema validation and the Settings API entirely. Distinct from BC-11 (a live setting update never reaches an already-built consumer) and BC-12 (a config key never reaches its runtime reader): in both of those a key EXISTS somewhere in the pipeline and the failure is in reaching it; here no key exists at all, so there is nothing for a setter probe or a config-key-reachability grep to find. The value is invisible to schema validation and to Settings, can silently diverge into two different literal defaults at different call sites with no single source to reconcile them, and often resolves once at import time, before any test or live Settings change could reach it.
- Incidents: 2026-09-16 survey — 252 `os.getenv`/`os.environ` calls across 186 distinct names read outside `config/`; 2026-09-19 follow-up inventory — 287 sites / 209 names, 178 of them read at import time, 14 names flagged with two defaults, of which 6 are genuine literal conflicts (the rest pair a literal with a computed default) — 2 fixed 2026-09-19, 4 pinned in the guard's shrinking set (`APPDATA`, `OPENAI_API_KEY`, `WIKI_BUDGET_S`, `WORKER_OBJECTIVE`) (`GATE_COSINE_THRESHOLD` 0.45 vs 0.50, one of the two readers dead; `REFLECTIONS_ON_DEMAND` on vs off); `HEAVY_TOPIC_MAX_TOKENS` names two unrelated constants under one env name.
- Find: DM-34 = `tests/unit/test_env_read_guard.py` (ceiling on setting-read sites + shrinking set of conflicting defaults)
- Closure: per-incident; ratchet only — DM-34's ceiling on setting-read sites and its shrink-only set of conflicting literal defaults are what exists today; the planned chokepoint (a per-setting `app_config` constant, or an audited `utils/env` accessor with a schema) that would actually remove existing sites is not built.
- Status: partial — guard stops growth; migration not started.
## M. New mechanisms (2026-09-20 attachment doc-generation session)

One mechanism from a 2026-09-20 evening session (fixing an attachment-sourced
document-generation turn — `docs/archive/PLAN_20260912_session_defects.md`-adjacent,
see `CLAUDE_CHANGELOG.md` "2026-09-20 evening") did not match any of the
existing classes closely enough to file as an incident. It takes BC-89: BC-88
had already been claimed by the 2026-09-20 env-read lane ("setting read straight
from the environment", `tests/unit/test_env_read_guard.py`), merged as PR #33. The other candidates from the same session (a downstream
consumer reading a narrower field than the one gathered, a deliverable
vocabulary with no expressible second member, a stream artifact reaching a
new consumer shape, an assumption validated only under the default
configuration) matched BC-25, BC-15, BC-44 and BC-82 respectively and are
filed as incidents there instead of stretched into new entries.

### BC-89 Small-budget structured LLM call on a reasoning-capable model
- Mechanism: a call expecting a single word/letter/short label (a classifier
  verdict, a pairwise vote, a category name) sets a small `max_tokens` without
  disabling the model's reasoning channel. On a reasoning-capable model —
  which model is active is a user setting (`config.yaml` `models.active`,
  changed frequently) — the reasoning channel consumes the ENTIRE budget
  before any visible token is emitted, so the call returns an empty string.
  Callers treat empty/unclear as a legitimate negative and fail safe to a
  hardcoded default branch, so the failure is silent: no exception, no retry,
  just the wrong path taken with high confidence. Distinct from BC-14 (a
  `TypeError` from a kwarg mismatch — this call SUCCEEDS, it just returns
  nothing useful) and from BC-46 (a structural input overriding a prompt
  instruction — here nothing overrides the instruction, the budget is simply
  spent before the instruction can be followed).
- Incidents: 2026-09-06 agentic decision calls sent NO reasoning key at all
  (kimi-k3 reasoned ~45s/round) — fixed via
  `generate_once(disable_reasoning=True)`; 2026-09-20
  `DocumentGenerator.classify_deliverable` was called with `max_tokens=8` and
  reasoning ON — kimi-k3 spent the whole budget in the reasoning channel
  (`[PromptCache] … completion=8`), returned empty, and the documented
  never-a-guess fail-safe silently chose "analysis" over the correct
  "derivative" branch (a resume-rewrite request was answered with a cited
  report ABOUT the resume) — fixed via `disable_reasoning=True` +
  `max_tokens=64`; 2026-10-08 the web-search trigger (`max_tokens=150`, JSON with reason + search_terms) truncated mid-object twice in one session — the budget fit the typical answer, not the tail of URL-heavy queries; DM-36's `max_tokens <= 64` threshold cannot see a 150-token cap (cap 400, PR #48).
- Find: DM-36 — `tests/unit/test_small_budget_llm_call_guard.py` (self-contained
  AST scan for a `Call` whose attribute/name is `generate_once` carrying a
  literal `max_tokens` keyword <= 64 with no `disable_reasoning=True`
  keyword); manually, grep `generate_once(` call sites whose prompt asks for
  "exactly one word/letter" and check `max_tokens` and `disable_reasoning`
  together, not just one of the two.
- Closure: per-incident (`disable_reasoning=True` + headroom at each found
  site); `tests/unit/test_small_budget_llm_call_guard.py` is a NEW ceiling
  ratchet (CM-02), not yet a repo-wide fix — its first run (2026-09-20) found
  5 sites total, 4 of them NEVER audited for this class before now:
  `core/prompt/proposal_filter.py` (pairwise proposal ranking, `max_tokens=4`),
  `gui/wizard.py` (API-key smoke test, `max_tokens=10`),
  `memory/fact_verification.py` (A/B/C adjudication, `max_tokens=4`),
  `memory/user_profile_schema.py` (category classification, `max_tokens=10`),
  and one sibling left inside the SAME file the incident was fixed in —
  `knowledge/document_generator.py`'s `_refine_topic` (`max_tokens=30`, no
  `disable_reasoning`) — a BC-58 sibling-coverage gap on day one of the guard.
- Status: partial — the two named incidents are fixed at their own call
  sites; the other four sites the guard's first run found have not been
  triaged (some may pin non-reasoning models via `model_name=` and be
  low-risk; none have been checked).

## N. New mechanisms (2026-09-21 model-roster session)

Registering three OpenRouter models (GPT-6 Astra, Claude Fable 5.1, DeepSeek V4.1 Flash) surfaced one
mechanism no existing class named. Every other finding of that day is filed as an incident on its class
(BC-04, BC-13, BC-37/38, BC-44, BC-47, BC-58, BC-59, BC-61, BC-69, BC-71, BC-76, BC-82, BC-83).

### BC-90 Per-route request-shape constraint lives outside the capability registry
- Mechanism: a provider route REFUSES (HTTP 400) a request shape that every other registered route accepts — an off-switch
  it does not honour, a selector it does not implement, a fixed parameter value. The capability registry records what a
  model CAN do (reasoning/vision/tools/caching) but not what its endpoint will not ACCEPT, so the shape is built from a
  literal at each send site, written against whichever model was active when the path was last debugged. Which model is
  active is a user setting that changes often, so the refusal appears only when the owner selects that model and only on the
  paths that send the shape (a recovery retry, a forced tool round) — it reads as a flaky provider. The public model catalog
  is not evidence either way: it listed `tool_choice` and `reasoning` as supported for a route that refused both shapes.
  Distinct from BC-10 (a registered entry missing from a parallel list: here no list has a slot for the fact), from BC-82
  (validated only under the committed default: that is how it stays hidden, not what it is) and from BC-89 (the call
  succeeds and returns nothing: here it is refused).
- Incidents: 2026-07-30 moonshotai/kimi-k3 400s on any top_p other than 0.95 (closed with the first request-shape row key,
  `forced_top_p`); 2026-09-21 `reasoning: {"enabled": false}` refused by anthropic/claude-fable-5 — registered since
  2026-06-09, so every `disable_reasoning=True` call on it (agentic tool rounds since 09-06, reasoning-only recovery, the
  BC-89 closures) had been failing — and by the two routes being added, anthropic/claude-fable-5.1 and openai/gpt-6-astra;
  same day anthropic/claude-fable-5.1 refused the named `tool_choice` the agentic forced-action round sends. A 09-13 patch
  for the same three models, derived from the catalog alone, had the tool_choice fact right for the wrong reason, missed
  claude-fable-5, and proposed an error string returned as content for the forced round.
- Find: DM-37 (paid, opt-in) `scripts/probe_model_request_shapes.py --run --all` — each row's declared constraints against
  the live route, plus the deployed substitute shape; then `rg -n '"reasoning"\]? *=|tool_choice|top_p' models/ core/` for a
  request object built from a literal outside the chokepoints.
- Closure: CM-01 — request-shape keys on the MODEL_CAPABILITIES row (`forced_top_p`, `reasoning_mandatory`,
  `forced_tool_choice`), one builder per shape (`resolve_top_p`, `reasoning_request_config`, `resolve_tool_choice`), all send
  sites call the builder; `tests/unit/test_model_request_shapes.py` drives the deployed generate paths with a capturing
  transport; registry parity validates the keys.
- Status: partial — the probe is manual and costs credits; adding a model should include one `--run --models <new>`; the gpt-5.x/GLM rows declare reasoning=False although the routes reason, so a small-budget call on them cannot send any off-switch (BC-89 exposure, unprobed).

### BC-91 Machinery text treated as content by a downstream consumer
- Mechanism: text the system itself appends to an assistant reply at delivery or read time (guard notices `> ⚠️ …`, the read-time personal-claim MARKER, `[unverified action claim]`) is later consumed by a component that assumes it is reading the reply — a dedup key, an audit, a digest, a planner digest, a render — so the machinery changes identity, verdicts or context. Distinct from BC-75 (the model's OWN narration laundered into a store) and BC-45 (display ≠ stored): here display == stored, and the consumer is wrong about what the bytes ARE.
- Incidents: 2026-09-22 top-up dedup key mismatch on the read-time marker (3 duplicate 14 K-char pastes); 2026-09-22 personal-claim audit over the calendar notice (3 "insufficient" from the guard's own text; marker applied to the stored reply); 2026-09-22 the notice + marker carried into [LAST EXCHANGE FOR CONTEXT] and the planner's context; 2026-09-11 (B12/B13) the reverse direction — an UNMARKED stored claim read as settled fact — is what created the markers in the first place. 2026-09-22 review: adjacent authored blockquotes prevented notice stripping, while broad warning-tail stripping could discard authored text. Registered delivery notices and suffix-boundary regressions constrain removal.
- Find: DM-38 (gate) — `python scripts/check_bug_classes.py scan --root .`; for a consumer OUTSIDE its declared sites: `rg -n '\.get\("(query|response|content)"' core/prompt/ gui/ | grep -v _canonical_turn_key` (raw identity/digest of a stored turn), any audit/digest fed a name that was rebound `… + <suffix>`, any render of a stored assistant turn without `strip_delivery_notices`, any `"> ⚠️"` literal outside `utils/read_time_markers.py` (`rg -n '> ⚠️' --glob '!tests/**' --glob '!utils/read_time_markers.py'`).
- Closure: `utils/read_time_markers.py` (single definition of every marker AND every notice family: the `NOTICE_*` openings are the registry AND the strings the emitters compose through `delivery_notice(NOTICE_*, detail)` — one copy, no drift; `strip_read_time_markers`, `strip_delivery_notices` (suffix-only: registered families at the tail, an authored blockquote before them survives), `strip_machinery`); all seven emitters (`core/action_claim_guard.py`, `utils/web_evidence_receipt.py`, `gui/handlers.py`) route through the factory; the two delivery sites share `_apply_delivery_revisions` (grounding → personal-claim on the revised body, guard suffix reattached once); `_canonical_turn_key` and both top-up/floor fillers strip machinery; receipts and the read-time annotator hash machinery-free text; renders strip delivery notices before re-annotating. Tests: `tests/unit/test_read_time_markers.py`, `test_builder_topup_dedup_parity.py`, `test_read_time_markers_formatter_strip.py`, `test_handlers_calendar_backstop_user_words.py`.
- Status: partial — DM-38 gates the declared sites and the emitter registry (landed 2026-09-22, policy 2026-09-22.1, 326-case harness), behavioral tests cover the known consumers; it is not whole-program taint analysis, so a NEW consumer shape outside the declared sites still needs the BC-58 sibling review. Structured notice storage (notice as metadata, not bytes in the reply) and full G12 closure remain open. 2026-10-25 (PR #107, lane NOTE): the user-side notes the system appends to the user's message (`[ATTACHMENT NOTE]`, `[DEADLINE NOTE]`, `[SELF-REFERENCE NOTE]`, `[ACTIVE DOCUMENT]`) are prompt-only — one definition (`USER_SIDE_NOTE_PREFIXES` / `is_user_side_note_line` in `utils/read_time_markers.py`), one carrier (the prompt-only-notes ContextVar in `core/context_pipeline.py`, read only by `Orchestrator.build_full_prompt`), stripped before storage (`gui/handlers._strip_prompt_only_suffix`), so they no longer reach topic, query rewrite, thread context or the stored user text; notes stored before the fix stay (owner cleanup).

### BC-92 Separator discarded at a split and re-guessed at the join
- Mechanism: a producer tokenizes text on its separator and yields the tokens WITHOUT it; each consumer then rebuilds the text by inserting separators by rule ("add a space unless the next token starts with punctuation", "append token + ' '"). The rule cannot be right: whether a space preceded a token is information the split threw away, so every rule is wrong for some shape — opening vs closing quotes, runs of spaces, indentation, a leading newline — and different consumers guess differently, so the same model text reaches display, storage and the CLI in different forms. It reads as a model quirk because the damage is small and sits in the model's own words. Distinct from BC-44 (an artifact the MODEL emitted leaking through) and BC-45 (display ≠ stored by a different path): here the model's text was correct and our reconstruction corrupted it.
- Incidents: 2026-10-08 audit of the 10-07/08 session — kimi-3 streamed `' points to "' + 'less worse,"'`; `ResponseGenerator.generate_streaming_response` split the buffer on " " and yielded bare words, `gui/handlers.smart_join` declined to insert a space before a word starting with `"`, so every OPENING quote was glued to the preceding word (`points to"less worse," not"wouldn't`) on ~25% of stored turns since at least 2026-09-19; the same split dropped empty tokens (indentation in streamed code), the non-streaming fallback used `content.split()` (newlines lost), and two more consumers (`core/orchestrator.py` CLI path, `core/best_of_handler.py` fallback) appended `chunk + " "`.
- Find: DM-40 — `tests/unit/test_stream_join_guard.py` (regex scan of production modules for a stream chunk joined with a hand-inserted space, and for `buffer.split(" ")` in the generator; sensitivity case pins the original lines); manually, for any new producer/consumer pair: `rg -n "\.split\(\s*[\"'] [\"']\s*\)|\+\s*[\"'] [\"']" <dirs>` and ask whether the joiner can know what the splitter dropped.
- Closure: CM-01 — the separator stays ON the chunk (`core/response_generator.split_at_last_whitespace`; flush paths `rstrip` only), every consumer joins through ONE `core.response_generator.smart_join` (no-op concatenation for separator-carrying chunks; the punctuation rule now applies only to bare-word producers such as stubs and markers). Tests: `tests/unit/test_response_generator_stream_spacing.py` drives the deployed generator with the verbatim live deltas through all three consumers and requires byte equality (fails 10/11 on the pre-fix base).
- Status: closed — the guard fails on recurrence of either half. Historical stored turns keep the glued quotes (cosmetic; no repair planned).

### BC-93 Empty-iterable reduction
- Mechanism: `max()`/`min()` (or `[0]`, `next()`) over an iterable that a degraded upstream path can leave empty raises `ValueError`; the caller's broad `except` (BC-47-shaped) converts the crash into the SAFE-LOOKING default, so the failure is invisible and the stages after the reduction never run. In the tone detector the empty value is produced ON PURPOSE by the degraded paths (`raw_scores={}` when there is no embedder / no exemplar embeddings / encode raises) and consumed by a reduction written for the healthy path; a second reduction ~70 lines later already carried `default=0.0`, so the author knew the shape and missed one site.
- Incidents: 2026-10-13 `utils/tone_detector.py` `_detect_crisis_level_impl` `max(raw_scores.values())` — with the embedder weights absent (first-run download failed), every non-keyword, non-casual message crashed, `core/context_pipeline.py` logged a one-line warning and returned CONVERSATIONAL, skipping the arbiter and the domain-strain floor (distress answered as chat). Sibling audit the same day (`oct13_runs/TONE/max_min_triage.md`): 60 single-argument `max`/`min` calls without `default=` in the app dirs, all other sites guarded or structurally non-empty.
- Find: stdlib `ast` scan of core/memory/knowledge/utils/api/gui/models/processing/config for `Call(Name in {max,min})` with exactly one positional argument that is not a literal list/tuple/set, no `default=` keyword; then for each hit check whether an emptiness test dominates the call and whether any upstream path (error, degraded mode, empty store) can produce an empty iterable. Also `rg -n "raw_scores=\{\}|return \(.*, \{\}\)"` for producers that signal failure with an empty container.
- Closure: `default=`/dominating guard at the call (tone detector fixed), plus an explicit degraded-mode signal where the empty value MEANS something (`semantic_unavailable` forces the arbiter, skips exemplar teaching, labels the result). The broad handler in `core/context_pipeline.py` now uses `logger.exception` with a `# degrades:` marker. Tests: `tests/unit/test_tone_detector_degraded.py` (19 of 20 fail on the pre-fix base).
- Status: partial — no scanner (guard files reserved this lane); the sweep is manual and found no other reachable-empty site, but new reductions are unguarded by construction.

### BC-94 Wall-clock test fixture crosses a calendar boundary
- Mechanism: a test builds "recent" from the wall clock (`datetime.now() - timedelta(minutes=N)`) and hands it to code that treats a calendar-day change (or an hour/weekday edge) as meaningful. The fixture means "same session / today" for all but the first N minutes after midnight, so CI goes red in a narrow recurring window and passes on rerun.
- Incidents: 2026-10-12 master CI red 00:00-00:05 UTC on fa2c7eb — `tests/unit/test_sep22_formatter_machinery_strip.py` (now `test_read_time_markers_formatter_strip.py`) vs `core/prompt/formatter.py` `_detect_session_boundary` (`prev.date() != curr.date()`), fixed 7d8b4c3. 2026-10-14 audit of the 12 now-minus-minutes files: `tests/unit/test_prompt_builder_methods.py::test_last_exchange_attached_within_session` had the same flip (proven: fails with the clock forced to 00:03, passes after the clamp); the other 11 compare elapsed time only. Side finding: `test_last_exchange_skipped_on_calendar_day_change` skips itself outside the hour after midnight, so the day-change branch is almost never exercised. 2026-12-01 master CI red at 00:49 UTC on 3ec43cc (the push after PR #119, which does not touch the file): 12 tests in `tests/unit/test_token_manager_probe_visibility.py`, added 10-28 after both audits, built `now - timedelta(minutes=70..110)` from a variable bound to the wall clock, the shape the guard did not match; the session rule read those turns as the previous day for about 75 minutes after midnight UTC (18:00 to about 19:15 US Central).
- Find: `rg -n "datetime\.(now|utcnow)\(\) - timedelta\((minutes|seconds|hours)=" tests` and `rg -n "time\.time\(\) - [0-9]" tests`; per hit, grep the production path for `.date()`, `.hour`, `.weekday()`, "today", date-keyed strftime. Elapsed-only comparisons (`total_seconds()` vs a TTL) are safe. Prove a flip by forcing the module's `datetime.now()` to 00:03 (pytest plugin pattern: `~/daemon_exec/oct14_runs/WALL/fake_clock_plugin.py`; the 11-30 audit's whole-session version, which needs the private `time_machine` install: `~/daemon_exec/probe_tests_pinned_clock_1130_runs/force_clock.py`). A variable bound to the clock first (`now = datetime.now()` … `now - timedelta(minutes=…)`) is found by the guard's syntax-tree detector, not by `rg`.
- Closure: clamp to today's midnight (`max(now - delta, midnight)`) or freeze the clock for session-boundary tests. The shared helper is `tests/unit/helpers_fakes.pinned_datetime(now)` (2026-11-30): patch it over the `datetime` name of every module whose clock the code under test reads, and build the fixture from the same value; it keeps `isinstance(x, datetime)` true for ordinary timestamps, which a plain subclass does not.
- Status: partial — 2026-10-15 (lane CLOCK): every `now()/utcnow() - timedelta(minutes|seconds=…)` fixture under tests/ audited at shifted clocks (00:00–23:59:50); 2 at risk fixed by pinning the clock the deployed code reads (test_oct13_b4r_user_stated_ranking (now `test_gatherer_memory_user_stated_ranking.py`), test_oct14_usr_candidates (now `test_gatherer_memory_user_stated_candidates.py`)), 26 lines marked `# clock-safe: <reason>`; guard tests/unit/test_wall_clock_test_guard.py (ceiling 0 unmarked). 2026-10-23 (lane TIME): the `hours=` and `time.time() - N` shapes audited at seven forced clocks (incl. 00:00:30 and 23:59:50); 1 file at risk fixed — `test_context_pipeline_stm_skips_probe_turns.py` (the session helper treats a date change as a session boundary; 16 tests failed at 00:00:30) by pinning the clock `core.prompt.token_manager`/`core.context_pipeline` read; 75 lines marked; the guard now covers all three shapes at ceiling 0. 2026-11-30 (third incident): the guard gained a syntax-tree detector for a name the file binds to `datetime.now()`/`utcnow()` and then subtracts a sub-day `timedelta` from, including inside a helper that receives it under the same name; the 13 files / 49 lines of that shape were run at nine forced clocks (00:00:30 to 23:59:50); 2 files at risk fixed by pinning (`test_token_manager_probe_visibility.py`: 12 tests failed until about 01:15; `test_corpus_manager_test_turns_not_recalled.py`: 8 tests failed at 00:00:30), 38 lines marked; ceiling 0. 2026-12-01 (same lane, after merging master): two files of the shape arrived with PRs #120/#122 after the lane was cut (`test_answer_prompt_evidence_survival.py`, `test_main_prompt_evidence_under_budget.py`) and the detector failed on the combined tree; both pass at the nine forced clocks unchanged (their checks hold whichever session a turn falls in), 6 lines marked. Not covered: multi-line `timedelta(` calls under the line patterns, a wall-clock value passed to a helper under a different parameter name, and a conditional expression as the right operand (`now - (timedelta(minutes=5) if c else timedelta(days=2))`).

## O. New mechanisms (2026-10-14 evening turn audit)


### BC-101 Absolute wall-time bound in a test on shared hardware
- Mechanism: a test that means "these calls overlapped" / "this did not wait for X" / "the deadline fired" asserts an absolute upper bound on a measured duration (`monotonic() - t0 < 0.5` around two 0.3 s fakes). The bound has 0.1-0.2 s of headroom, which a loaded shared CI runner (noisy neighbours, GC, cold imports) exceeds; the test is green locally and on most runs, red on a README-only PR, green on rerun. The property under test is ORDER or OVERLAP, which per-call (start, end) stamps express exactly with no clock threshold.
- Incidents: 2026-10-22 PR #96 (README-only) CI attempt 2 — `tests/unit/test_tone_decision_model_arbiter.py::test_shadow_wall_time_is_the_max_of_the_two_not_the_sum` took 0.552 s against `< 0.5`. Same-audit hits of the same shape: `test_decision_model_client.py::test_run_with_shadow_runs_concurrently` (`< 0.35` for two 0.2 s naps), `test_gatherer_wiki_deadline.py::test_three_terms_run_concurrently_in_order` (`< 1.8`), `test_shutdown_processor_budget_paste_guard.py` (`< 0.5` for "sibling not blocked"), arbiter timeout test (`1.4 < e < 2.0`, 0.2 s headroom), deadline tests with 0.2 s headroom (`<= 0.5 + 0.2`, `<= 0.3 + 0.2`). Sibling (a different mechanism, same CI attempt 1): the LLM proxy answered 403/429 and closed before reading the request body, so the client's second send hit EPIPE (single instance, fixed in `agent_branch/llm_proxy.py`).
- Find: DM-48 — `tests/unit/test_elapsed_bound_test_guard.py`; manually `rg -n "assert .*(monotonic|perf_counter|time\.time|total_seconds).*<|elapsed\s*<" tests -g '*.py'`. Per hit ask: is the intent ordering/overlap/"did not wait" (convert to stamps) or a genuine timeout (keep, headroom >= 2x expected or >= 1 s, mark).
- Closure: structural assertions on per-call monotonic stamps (the arbiter `FakeMM` now records `(start, end)` spans); genuine timeout bounds carry `# timing-safe: <reason>`; the guard ratchets unmarked upper bounds at ceiling 0. Lower bounds (`elapsed >= 0.1`) are safe and unflagged. Not covered: multi-line asserts, bounds checked via a helper, `pytest.approx`/`wait_for(timeout=)` style implicit bounds.
- Status: partial — 2026-10-22 lane FLAKE: 18 lines converted or marked across 11 files; guard at ceiling 0. 2026-10-27 (PR #110 fixup f0c8b6f; PR #111): the pre-push unit pass flagged an unmarked `elapsed < 3.0` in the STM-timeout test — it now carries `# timing-safe:` with its headroom reason (a hand-picked guard list had missed it); and `test_process_signals::test_without_handler_sighup_kills` was hardened (the child sets `SIG_DFL` itself and is always killed in a `finally`, so a pytest process that ignores SIGHUP can no longer leave a spinning child).
### BC-102 Floating transitive dependencies on a fresh install
- Mechanism: an install path (CI, Dockerfile, build docs) runs `pip install -r requirements.txt`, which pins only direct dependencies; every transitive package resolves to its newest release at install time. A same-day upstream release changes behaviour with no code change, and a library that caches its own load failure quietly turns it into fallback behaviour, not an error. The developer's machine keeps its old versions, so local runs and the pre-push pass stay green while CI goes red.
- Incidents: 2026-10-24 PR #103 — `preshed` 3.0.14 (released 21:39 UTC) reached CI 35 min later; `spacy.load("en_core_web_sm")` raised `OverflowError` in `Tokenizer._flush_specials`, `memory/fact_extractor._get_nlp` cached it at DEBUG, and 167 spaCy-dependent tests took their no-parser paths. The same review found `requirements.lock.txt` (09-20) matched neither the live interpreter nor CI, and requirements.txt's exact torch/numpy/requests/google-auth pins were not what the live env ran.
- Find: `rg -n "pip install[^\n]*-r requirements.txt" -g '!*.lock*'` and flag any line without `-c requirements.lock.txt`; `python scripts/refresh_lock.py --check` with the live interpreter (stale lock or inconsistent env → exit 1); the startup `[Preflight]` drift warning.
- Closure: `scripts/refresh_lock.py` (lock = dependency closure of requirements.txt + CI tools, from the live interpreter; refuses an internally inconsistent env); every CI install, the Dockerfile and the build docs use `-c requirements.lock.txt`; a spaCy lemma tripwire step in CI; `.github/workflows/deps-canary.yml` (weekly, newest versions, informational); `_get_nlp` logs a present-but-unloadable model at WARNING; `utils/preflight._check_dependency_drift`. Not covered: nothing fails if a NEW install path omits `-c`.
- Status: partial — 2026-10-24 lane DEPS.
### BC-103 Model left to compute a quantity the code already knows
- Mechanism: a prompt renderer emits raw operands (a clock time, a day-only label such as "(today)", a gap line bound to nothing) and leaves the model to derive the quantity it will state: an age, a duration, a count, a difference, a weekday. The model does the arithmetic silently and gets it wrong with full confidence, although the code had the operands and the computation was free. Every per-quantity closure so far (weekday vs date, streak day counts, claim dates, pattern counts) closed one quantity; nothing covered the mechanism.
- Incidents: 2026-10-25 16:07 (kimi-3) — the previous message at 16:06 rendered as `2026-10-25 16:06 (today)` in [RECENT CONVERSATION] (`utils/time_manager.format_relative_timestamp` labelled ages only at day granularity) and, in a separate block, `Time since last message: 1 m`; the reply said "Given how wrecked you were feeling an hour ago". Every runtime check missed it: grounding skipped ("no_checkable_claims"), the personal-claim auditor judges support not timing, the claim ledger checks only user-stated figures, `weekday_date_mismatches` ran only on grounding corrections. Same audit: future timestamps rendered `(-1 days ago)`; the agentic loop's renderers printed raw `ts[:19]`. Earlier instances of the mechanism: 2026-07-25 [TIME CONTEXT] "53 m" pacing (BC-30), 2026-09-05 streak counts copied across days (BC-51), 2026-09-01 weekday/date pairs (CM-03 `weekday_date_mismatches`).
- Find: DM-49 `tests/unit/test_prompt_timestamp_label_guard.py` (strftime-in-prompt ratchet + deployed-renderer age fixtures); for any new prompt section, list the figures it prints and ask whether the model must subtract, count or compare them to use them. Reply side: `figure_check_findings` in `logs/turn_records.jsonl` and checker `figure_check` rows in `logs/checker_findings.jsonl`.
- Closure: supply — compute the quantity and render it beside its operand: `format_relative_timestamp` / `render_timestamp_label` give sub-day ages ("today, 1 min ago", "yesterday, 16 h ago", "today, in 30 min"), the pacing line names the message it measures. Verify — `core/figure_check.py`: every in-scope reply figure (about the user, the conversation, the user's data or Daemon) is classified copied / derived (fixed operator set: elapsed, weekday, sum/difference, list count, unit conversion) / unsupported; only moment "ago" phrases bound clause-level to an unambiguous referent and weekday/date pairs are corrected in the delivered body; day-scale phrases, copied mismatches and unconfirmed elapsed phrases are logged (`figure_check.log_classes`) for precision labelling. Tests: `tests/unit/test_figure_check_provenance.py`, `tests/unit/test_handlers_figure_check_delivery.py`.
- Status: partial — 2026-10-25 lanes FIGA + FIGB (PR #106); copied_mismatch / unsupported are log-only until labelled; non-time derived figures are classified but never corrected. 2026-10-27 (PRs #110 S1, #112 CHK/DAY): the day-count closure — a user's own count is stored with the date it was said (`memory/day_count_anchors.py`, `data/day_count_anchors.json`, written by the `day_count_anchors` post-response hook, config `day_counts`), projected to today and supplied as `[YOUR DAY COUNTS]`; explicit start dates, week counts and ended episodes are parsed in `utils/streak_claims.py`; note items render `[note dated <date> (<age>)]`. Three more figure_check log classes — `cross_owner_date`, `unsupported_detail`, `stale_day_count` — are LOG-ONLY (`figure_check.correct_classes` unchanged); `unsupported` figures are logged with their clause for labelling. The 10-26 grounding-verifier measurement (0 of 7 judgeable flags correct) is the reason log-only stays until the labelled precision sheet exists.

### BC-104 Date used as an artifact's identifier
- Mechanism: a durable, living artifact is NAMED by when it was made instead of what it is -- a test/source/script file or
  directory (`test_sep10_*.py`, `sep30HideSurfaces.test.tsx`, `apply_20260903_cleanup.sh`), a living doc
  (`PLAN_YYYYMMDD_audit_repairs.md`, one of 12 such top-level docs), a branch (`fix/oct27b-...`), a commit subject ("ledger: re-pin ... after the oct27b
  lanes"), a PR title ("Oct-25c bundle: ..."). The name says nothing about content, decays the moment the next batch lands,
  breaks every reference when it is finally corrected, and defeats grep-by-topic. The first fix covered only `tests/`
  (PR #81 + test_test_file_naming_guard.py), so the same mechanism survived in the frontend tests, scripts, docs, git
  subjects, branches and PR titles.
- Incidents: test files renamed by module (tests/RENAMES.tsv, 2026-10-16) with one ledger-anchored exception;
  `web/src/sep30HideSurfaces.test.tsx` missed because the guard never looked outside tests/; 12 dated top-level docs;
  `scripts/apply_20260903_cleanup.sh`; 33 of 245 commit subjects, 11 PR titles and 67 of 85 merged branch names since
  2026-10-01 (measured 2026-10-27).
- Find: `python scripts/naming_policy.py paths --tracked` (files, docs, root); `python scripts/naming_policy.py range
  <base> <head>` (commit subjects); `branch <name>` / `pr-title "<title>"` for the other surfaces.
- Status: partial — file names enforced by tests/unit/test_dated_names_guard.py; commit subjects, branches and PR titles once the owner applies the drafted naming.yml, commit-msg and pre-push pieces.
- Closure: `scripts/naming_policy.py` is the one definition (date_tokens, surface checks, allow rules for archival folders /
  record ids / the single ledger-anchored test, one traversal contract incl. an unclassified-new-top-level-dir rule);
  `tests/unit/test_dated_names_guard.py` enforces CODE scope on the working tree; `.github/workflows/naming.yml`
  (required check, `edited` trigger), `hooks/commit-msg` and `hooks/pre-push` run the tracked-file and range modes.
  Archived point-in-time docs live in `docs/archive/`. Residual: docs/execution/** frozen records still quote the old
  doc paths; local-only handoffs/plans are never checked.
- Related: BC-63 (source-reading tests tied to paths), BC-86-style ratchets (convention drift guard pattern).


### BC-105 Probe traffic visible through an unfiltered reader
- Mechanism: owner `[test]…[/test]` probe turns are stored like real turns so a multi-turn probe can see its own
  history. Isolation is then applied per reader of "recent turns": each fix filtered the reader where the leak was
  seen, and the next leak came through a reader nobody had listed (25 call sites read `get_recent_memories`). A real
  turn then reasons from probe content as if it were the user's own conversation, and its reply — stored as a real
  turn — carries the probe forward.
- Incidents: 2026-10-16 probes in derived artifacts (summaries, facts, narrative — `derivable_entries`);
  2026-10-18/20 probes recalled after their session (retriever, expander, insight sweep, STM/tone windows, gate
  prior turn); 2026-10-28 13:07 a real "Hey" 1 h 16 min after six probes (same session by the 2-hour rule) got all
  four probe exchanges in [RECENT CONVERSATION]/[LAST EXCHANGE], and memory/thread_manager.py counted them
  ("message #4 … about In The New"); the reply treated the résumé probe as open business.
- Find: DM-50 — `tests/unit/test_recent_turns_probe_visibility_guard.py` (AST scan for raw
  `<corpus manager>.get_recent_memories(` outside the accessor; allowlist of non-turn-path readers with reasons).
- Status: closed — on the turn path; DM-50 is green with ceiling 0; one accessor applies the visibility rule (a real turn sees no
  probe turns; a probe turn keeps its in-session probes), `drop_prior_session_test_turns` is its single predicate,
  `memory.fact_source.is_test_turn` the single detector.
- Closure: the accessor + DM-50 ceiling 0; new turn-path readers must use it or be allowlisted with a reason.
- Related: BC-58 (meta-class this specialises), BC-98 (same closure shape for quarantine, DM-46), BC-91.

### BC-95 Positional index used as durable identity in a mutable collection
- Mechanism: an ordinal (block number, list index, loop counter) is persisted as part of a record's identity (a tag, an id) and later compared against positions in a collection that is trimmed, re-sorted or rebuilt. After the shift the stored ordinal names different content, so "is block b done?" is answered about the wrong rows — work is silently redone for old content and never done for new content.
- Incidents: 2026-10-14 `memory/shutdown_processor.py` tagged consolidator summaries `block_n:{N}:{b}` = position in the time-sorted non-summary slice of the corpus, which `corpus_manager` trims to 2,000 entries oldest-first (summaries included). Every trim shifted positions and evicted old tags; the "missing" indices were re-summarized from whatever content then sat there. Measured on the live store: every summary created in October covered Aug 17 – Sep 19, one Aug-18 window was summarized 5 times, 29 exact-overlap re-summaries going back to 2026-04-25, and NOTHING after 2026-09-19 was ever summarized (607 conversations). [RECENT SUMMARIES] showed a Sep 17-19 summary stamped 10-13 with bare dates ("homework due on the 27th, a Sunday"). A second reader of the same identity (`gui/launch.py` backlog estimate) reported a backlog computed from the same tags.
- Find: DM-41 (`tests/unit/test_positional_identity_guard.py`); manually, for any `enumerate(`/`range(len(` loop that writes a tag or id: is the collection the index points into ever trimmed, re-sorted or rebuilt?
- Closure: identity by content — `memory/summary_coverage.py` (coverage = the summaries' `temporal_anchor_start/_end`; watermark = max end; blocks = full blocks of entries newer than the watermark; unreadable coverage → no summaries that shutdown, never a blind re-summarize); new summaries carry no positional tags; anchors computed with the watermark's own normalizer. Tests: `tests/unit/test_summary_coverage_content_time.py` (deployed `process_shutdown_memory` trim-shift case fails on the pre-fix base).
- Status: partial — the summary path is closed and DM-41 ratchets new positional identities at ceiling 0; the 29 historical re-summaries stay until the owner quarantines them (`scripts/report_summary_coverage.py`); gaps BEHIND the watermark are by design not back-filled.

### BC-96 Production time consumed as content time
- Mechanism: a derived record (summary, reflection, note, fact) is stamped with the time it was PRODUCED, and a reader sorts, filters or labels it by that stamp as if it were the time of the content it describes. Any late generator, backlog drain or re-derivation makes old content look current.
- Incidents: 2026-10-14 `MemoryRetriever.get_summaries` → `get_recent('summaries')` sorted by metadata `timestamp` (creation) and `_format_summary_section` rendered that stamp, so a Sep 17-19 summary led [RECENT SUMMARIES] as "2026-10-13T18:55" (with BC-95 feeding it old content); 2026-09-06 facts surfaced past-dated EVENTS as current because the observation time stood in for the event time (closed then by `claim_kind`/`event_date`/`observed_at`).
- Find: DM-42 (`tests/unit/test_derived_time_guard.py`); for any derived collection, check that both the sort key and the rendered date are content time: `rg -n "get_recent\(" core memory` and read what each caller renders.
- Closure: content-time key at one chokepoint per side — `MemoryRetriever._summary_item` / `_corpus_summary_item` (timestamp = content end, `created_at` kept, `covers` label), `get_recent(time_keys=...)`, corpus `covers_start/_end` + `summary_coverage.corpus_content_time_raw`, formatter `[covers A – B]`; facts via `fact_source.classify_claim_time`.
- Status: partial — summaries and facts closed; reflections (created at session end, creation ≈ content) are not keyed; daily/weekly notes and synthesis results unaudited.

### BC-97 Non-specific provenance annotation
- Mechanism: a provenance or verification tag is attached at the ITEM level ("some claims here were not verified") instead of naming the claim, and it fires on most items. The consumer — usually the model reading its own earlier replies — cannot tell which statement is suspect, learns to ignore the tag, and re-asserts the unverified claim with the tag sitting next to it.
- Incidents: 2026-10-13/14 the personal-claim read-time marker was appended to almost every stored assistant reply (it fired whenever `insufficient_count > 0`, i.e. on nearly any reply that interpreted anything); "sim HW 4 isn't due until the 25th" (another course's calendar event, BC-51) was repeated in four later replies over two days, including directly after the user's correction "It is all due at the end of the semester" (BC-75). 2026-10-11 beta session: the then-generic marker on a stored reply was read as "my own guess" about a job the user had stated (B4 reworded it; still non-specific).
- Find: DM-43 (`tests/unit/test_claim_marker_specificity_guard.py`); for every read-time marker or warning: does it name its referent, and what fraction of rendered items carry it? A tag on most items is noise.
- Closure: the receipt carries `flagged_spans` (exact reply substrings of unsupported PERSONAL-kind claims, ≤3, stored only with the reply — telemetry/debug stay excerpt-free); `annotate_personal_claim_memory` renders one quoted span marker per claim, nothing for an empty list, and the generic marker only for legacy receipts; `strip_machinery` removes the family; clipping consumers use `marker_suffix`. Tests: `tests/unit/test_personal_claim_provenance_claim_span_markers.py`.
- Status: partial — the personal-claim path is closed; the `[unverified action claim]` self-note tag is item-level too (unaudited); stored legacy receipts keep the generic marker until they age out; the first-instance conflation (BC-51) is not detected at generation.

## P. New mechanisms (2026-10-15 quarantine follow-up)

### BC-98 State flag set on one copy of a dual-stored record
- Mechanism: a record is persisted in two stores (a Chroma document and a dict in the rolling corpus JSON). A state flag — quarantine, supersession, is_current — is written through the first store's API, and the second store's readers never consult it, so the record stays live through every reader of the other copy.
- Incidents: 2026-10-15 33 owner-approved quarantines (29 re-summaries, 3 conversations and a reflection asserting a wrong due date, BC-95/BC-51) were flipped through `MultiCollectionChromaStore.update_metadata`; `CorpusManager` content readers (`get_recent_memories` → [RECENT CONVERSATION], `get_items_by_type("reflection")` → corpus-first `get_reflections`, `get_summaries`, `search_keyword`, `get_recent_within_hours`) and the shutdown summary selector never called `is_quarantined`, so the 3rd-newest turn and the newest reflection kept surfacing and a flagged turn newer than the summary watermark would have been summarized again. Sibling (closed 2026-10-15): `memory/curation/adapters.py` `apply_change`/`revert_change` touched Chroma only while `curation/engine.py` held an unused `corpus_manager` — every curation-engine quarantine of a conversation/summary/reflection had the same gap.
- Find: DM-46 (`tests/unit/test_corpus_quarantine_guard.py`); manually, for any metadata flag a retrieval filter reads: list every store the record lives in and check that each store's readers apply the same predicate.
- Closure: one visibility predicate per store — `CorpusManager.visible_entries()` (content readers, the episodic cache re-filtered at read time; count/maintenance paths keep `.corpus`) beside `memory.utils.is_quarantined` on the Chroma side — and one copy matcher/flagger, `memory/quarantine_sync.py` (`match_corpus_index` by structural equality, ambiguous/missing reported never guessed; `set_corpus_flag`), used by `scripts/quarantine_memory.py` (dry-run-first, daemon-guarded, one pre-image, flips both). Tests: `tests/unit/test_corpus_manager_quarantine_readers.py` (fails on the base), `tests/unit/test_quarantine_sync_matcher_and_tool.py`. The curation engine uses the same matcher: `prepare_change` journals the corpus copy's pre-image (`ItemChange.corpus_outcome`/`corpus_before`), `apply_change` re-matches and flips it after the Chroma write, `revert_change` restores it idempotently; ambiguous or missing copies stay Chroma-only with the outcome recorded (`tests/unit/test_curation_corpus_quarantine.py`).
- Status: partial — the owner tool, every corpus reader and the curation engine are closed; supersession flags on facts are single-store (facts have no corpus copy).

## Detection methods (DM) — find instances without a full read

| ID | Method | Runs as | Classes |
|---|---|---|---|
| DM-01 | Raw-substring / negation audit: `rg` for `in <x>.lower()` and cue regexes not routed through `utils/trigger_match.py` | `check_bug_classes.py scan` — dm01_raw_substring (gated; contract v2 2026-09-13: no module exemption for importing the chokepoint, no lexical prefilter) | BC-01, BC-02 |
| DM-02 | Registry parity tests that walk a table and assert every entry is wired | `test_tool_wiring_parity`, `test_model_capability_wiring`, `test_budget_meters_rendered_sections`, `test_api_error_fail_fast` | BC-10, BC-15, BC-17, BC-22, BC-23 |
| DM-03 | Ordered-slice AST guard (content-anchored allowlist) | `tests/unit/test_ordered_slice_guard.py` | BC-18 |
| DM-04 | Same-instance before/after settings probe | test pattern, `test_settings_core_live_controls.py` | BC-11 |
| DM-05 | Read → mutate → read on one live instance | test pattern | BC-31 |
| DM-06 | Failure injection between the destructive and the recovery step | test pattern (`threading.Event` barriers, never sleeps) | BC-33, BC-35 |
| DM-07 | Real-driver contract: fixtures via the real writer, fakes validated on `chromadb.EphemeralClient` | test pattern | BC-20, BC-34, BC-64 |
| DM-08 | Assertion-sensitivity / perturbation proof: corrupt the provider or fixture, the test must go red | script in HANDOFF_20260909 §T01; `test_no_vacuous_assertions.py` | BC-62, BC-63 |
| DM-09 | Deployed-function adversarial probe with live texts as fixtures | `scripts/probe_*.py` pattern; regression fixtures | BC-04, BC-05, BC-06 |
| DM-10 | Telemetry queries over `logs/turn_records.jsonl` (`jq`): `tone_trigger` shares, `gate_reason` by mode, `grounding_flagged`, `wall_elapsed_s` outliers | shell | BC-06, BC-28, BC-50, BC-72 |
| DM-11 | Log-signature greps: duplicate trigger calls seconds apart; "Created sandbox" vs 0 executions; repeated per-turn WARNINGs | shell over `daemon_debug*.log` | BC-32, BC-41, BC-10 |
| DM-12 | Doc-claim verification sweep: read-only auditors, one per doc slice, claim → file:line | agents | BC-71 |
| DM-13 | Unignore rerun under the CI marker filter | shell | BC-66 |
| DM-14 | Peak-RSS measurement of the exact hook/CI selection under `systemd-run -p MemoryMax=` + `/usr/bin/time -v` | shell | BC-67 |
| DM-15 | Sibling-site enumeration after a fix: every read AND write of the primitive, every sibling by naming pattern | grep, manual | BC-58, BC-27, BC-13 |
| DM-16 | Config-key reachability: each YAML leaf → readers outside schema/app_config | `check_bug_classes.py scan` — dm16_config_key_reachability (report-only; YAML, app_config and consumer roots are required inputs; unsupported YAML shapes are unresolved candidates) | BC-12, BC-10 |
| DM-17 | `--apply` scripts without a `utils.daemon_guard.daemon_running` guard that runs before every apply-consuming statement (a mention in a comment, string or import is not a guard); `data/` literals in tests | `check_bug_classes.py scan` — dm17_apply_without_guard (gated; scripts and tests legs counted separately; unproven guard shapes are unresolved candidates) | BC-37 |
| DM-18 | Broad `except` returning an empty result beside a store call | `check_bug_classes.py scan` — dm18_except_returns_empty (gated; four required retrieval roots) | BC-20, BC-47 |
| DM-19 | Dead-call kwarg grep + kwargs-capturing fake client | grep + test pattern | BC-14 |
| DM-20 | Prohibitive prompt instruction → deterministic sibling check | grep `config/prompts/*.txt` | BC-46 |
| DM-21 | Contamination and junk reports on the deployed predicates | `scripts/report_claim_contamination.py`, `purge_junk_facts.py` dry-run, exemplar cap check | BC-54, BC-55, BC-56, BC-29 |
| DM-22 | Static floor: ruff bug rules, `compileall`, `vulture --min-confidence 90`, `git diff --check`, `PytestReturnNotNoneWarning` | CI + pre-push | BC-68, BC-62 |
| DM-23 | Live-turn probe + debug-dump review (designed turns, then `turn_records` and debug record line by line) — the only DM whose runtime is a HUMAN; automating it is the proposed third CI prong, `docs/PROBE_HARNESS_DESIGN.md` | owner relay | all E-family |
| DM-24 | Disposable-store runtime smoke and read-only budget replay | `scripts/audit_runtime_smoke.py`, `scripts/audit_context_budget.py` | BC-22–BC-26 |
| DM-25 | Controlled race reproduction (two threads into one loader; count invocations) | test pattern | BC-38, BC-39 |
| DM-26 | Receipt rollups (`scripts/latency_rollup.py`; web-trigger rollup planned) | shell, read-only | BC-72, BC-41 |
| DM-27 | Corpus-replay planner canary: run the deployed planner/STM stage over recorded turns, flag key points or resolved referents whose head noun is absent from the query + last exchange | script `(proposed)` | BC-51, BC-73 |
| DM-28 | Persisted-model-output sweep: for every tool/generator writing model text into a store later re-rendered into a prompt, check write-path attribution stripping and read-path provenance marking | grep + manual | BC-75 |
| DM-31 | Public function asserting live budget/toggle state through a literal default (`remaining_credits: float = 100`, `web_search_enabled: bool = True`); `None` = "resolve it" is the fix shape | `check_bug_classes.py scan` — dm31_live_state_default (gated) | BC-78, BC-11, BC-12 |
| DM-30 | Keyword-boundary corpus diff: for every list compiled through `utils/trigger_match.py`, diff old vs new match sets over the corpus's word tokens and review BOTH directions (lost tokens must be unrelated words; gained tokens must be true inflections) | `scripts/probe_keyword_boundary.py`, read-only | BC-01 |
| DM-32 | Function-body import without a `# lazy import: <reason>` marker from the closed vocabulary, in the app packages + `main.py` (`scripts/` reported only); self-contained AST scan with a ceiling ratchet that every hygiene batch lowers | `tests/unit/test_import_hygiene_guard.py` (CM-02; allowlist gate at the plan's Phase 6) | BC-86, BC-11 |
| DM-29 | Changelog phrase-append signature: group `gained`/`added exemplar`/`extended regex` hits by touched function/list; ≥3 dated batches on the same one is the signature | `check_bug_classes.py scan` — dm29_phrase_append_signature (report-only; the judgment stays human; its untracked changelog input reports *unavailable* in CI, never a clean zero) | BC-76 |
| DM-33 | `gather(return_exceptions=True)` sites whose result is neither discarded nor routed through the shared classifier; self-contained AST scan with a content-anchored allowlist (CM-02) | `tests/unit/test_gather_results_guard.py` + `rg -n "return_exceptions=True" -A6 core memory knowledge gui utils api` | BC-87 |
| DM-34 | Env-read guard: ceiling on `os.getenv`/`os.environ` setting-read sites outside `config/` (ops/test/credential bucket excluded) + a shrink-only frozenset of env names with conflicting literal defaults | `tests/unit/test_env_read_guard.py` | BC-88 |
| DM-35 | Silent-swallow guard: ceiling on swallow-shaped `except` handlers (bare/`Exception`/`BaseException`/tuple, body only pass/continue/empty-return/debug-or-info log) with no `# degrades: <loss>` marker | `tests/unit/test_silent_swallow_guard.py` | BC-69, BC-70 |
| DM-36 | `generate_once()` calls with a literal `max_tokens` <= 64 and no `disable_reasoning=True` keyword; self-contained AST scan, ceiling ratchet (CM-02) | `tests/unit/test_small_budget_llm_call_guard.py` | BC-89 |
| DM-37 | Paid, opt-in: each registered model's DECLARED request-shape constraints against the live route (off-switch, forced tool_choice) plus the deployed substitute shape; dry run by default | `scripts/probe_model_request_shapes.py --run --models <alias…>` | BC-90 |
| DM-38 | Machinery-text consumers + emitter registry, four stdlib AST rules, gate: (1) both memory fillers in `core/prompt/builder.py` canonicalize every candidate via `_canonical_turn_key`; (2) each delivery site in `gui/handlers.py` hands a pre-suffix snapshot (no `*_suffix`/notice rebinding on the chain) to ONE ordered `_apply_delivery_revisions` pipeline, never calls a checker directly, and inside it the personal-claim check reads the grounding-REVISED body; (3) the three assistant-turn render sites in `core/prompt/formatter.py` rebind through `strip_delivery_notices`; (4) no `"> ⚠️"` literal outside `utils/read_time_markers.py` and every `delivery_notice(...)` opening is a registered `NOTICE_*` constant. Bounded to those sites — not taint analysis; 13 red/green mutation controls | `scripts/check_bug_classes.py scan` + `tests/bug_class_guards/test_scanners.py::TestDM38*`; behavioral mirrors in `tests/unit/test_read_time_markers.py` (emitter parity), `test_builder_topup_dedup_parity.py`, `test_handlers_delivery_revision_sequence.py`, `test_read_time_markers_formatter_strip.py` | BC-91, BC-20, BC-45 |
| DM-39 | Deployed graph lexical-junk gate, named-entity homograph controls and ingestion/extraction/expansion parity; required English lexicon, no silent dependency skip | `tests/unit/test_graph_utils_function_words.py` (ordinary CI fast/unit lane, not the stdlib structural scanner) | BC-55, BC-58 |
| DM-40 | Stream split/rejoin: production modules joining stream chunks with a hand-inserted space, or the generator splitting its buffer on " " (separator discarded); regex scan with a sensitivity case | `tests/unit/test_stream_join_guard.py` (ordinary CI unit lane) | BC-92 |
| DM-41 | Positional identity: AST scan for f-strings in identity slots (`tags`, `id`, `doc_id`, `*_id`) that interpolate a `range()`/`enumerate()` loop target; ceiling 0 + allowlist + sensitivity case | `tests/unit/test_positional_identity_guard.py` (ordinary CI unit lane) | BC-95 |
| DM-42 | Derived time: `get_recent('summaries')` without `time_keys=` (ceiling 0) + a deployed `get_summaries` ordering case (later-created/older-content sorts after earlier-created/newer-content) | `tests/unit/test_derived_time_guard.py` | BC-96 |
| DM-43 | Marker specificity: the generic personal-claim marker referenced only in `utils/read_time_markers.py`/`utils/personal_claim_provenance.py`; the deployed annotate never emits it for a span receipt, emits nothing for an empty list | `tests/unit/test_claim_marker_specificity_guard.py` | BC-97 |
| DM-44 | Gate Tier-1 scope: inside `evaluate_agentic_gate`, every Tier-1 keyword-matcher hit goes through `_tier1_keyword_hit` (code-strip + negation + head/tail scope on long messages); AST scan, ceiling 0, sensitivity case | `tests/unit/test_gate_tier1_scope_guard.py` | BC-06, BC-58 |
| DM-45 | Single completion judge: spy parity — the thread quick-resolver and the narrative completed-plan check both call `completed_plan_claims.clause_reports_completion`; AST: no keyword-set intersection in `check_quick_resolutions` | `tests/unit/test_completed_plan_claims_single_judge.py` | BC-26 |
| DM-46 | Dual-store visibility: AST scan of non-test code for raw `<corpus manager>.corpus` reads outside `memory/corpus_manager.py` (count-only allowlist with reasons + stale-allowlist check), and the CorpusManager content read methods may not touch `self.corpus`; sensitivity case | `tests/unit/test_corpus_quarantine_guard.py` | BC-98 |
| DM-47 | Recurrence-name gate: a profile fact whose relation carries a habit/routine/pattern token must have an own excerpt that the deployed `recurrence_claim_supported` accepts (read-only report with per-store disposition: profile / Chroma `facts` / graph edges / graph node attributes, present/absent/unresolved) | `python scripts/report_claim_contamination.py --out r.json --disposition-tsv d.tsv --with-stores [--inventory ids.txt]`; tests `tests/unit/test_fact_source_recurrence_claims.py`, `tests/unit/test_report_claim_contamination_recurrence.py` | BC-51, BC-04, BC-75 |
| DM-48 | Absolute elapsed-time upper bound in a test: single-line `assert` bounding a monotonic/perf_counter/time.time/`.total_seconds()` difference (inline or via an assigned variable) with `<`/`<=` must carry `# timing-safe:`; includes a detector self-test on the 2026-10-22 arbiter line | `tests/unit/test_elapsed_bound_test_guard.py` | BC-101, BC-94 |
| DM-49 | Prompt timestamp without a computed age: `strftime(` reaching prompt text in core/prompt or core/agentic outside `format_relative_timestamp` / `render_timestamp_label` (allowlist with reasons, exact ceiling) + deployed-renderer fixtures asserting sub-day ages | `tests/unit/test_prompt_timestamp_label_guard.py` | BC-103 |
| DM-50 | Probe visibility on the turn path: AST scan of core/gui/api/memory/utils for raw `<corpus manager>.get_recent_memories(` outside `memory/recent_turns.recent_turns_visible_to` (allowlist of non-turn-path readers with reasons, ceiling 0) + a planted-raw-read self-test | `tests/unit/test_recent_turns_probe_visibility_guard.py` | BC-105 |

The `check_bug_classes.py scan` rows above are pinned by
`config/bug_class_policy.json`: scanner IDs, modes, classes and input legs.
Together they are a scoped structural lane. Each scan computes the current
catalog/scanner coverage and lists every class without a registered scanner;
ordinary behavioral unit guards are reported separately from that structural scope. A green scan is not a behavioral guarantee for any class.
Baseline candidates and their per-occurrence reviews live in
`config/bug_class_baseline.json` and `config/bug_class_dispositions.json`.

## Closure methods (CM) — what has actually stopped a class

| ID | Method | Examples |
|---|---|---|
| CM-01 | One chokepoint module, adopted at every site | `utils/trigger_match.py`, `utils/ordered_slice.py`, `utils/safe_json.py`, `utils/daemon_guard.py`, `memory/fact_source.py`, `utils/privacy_redaction.py`, `sanitize_for_storage`, `ACTION_SPECS`, `MODEL_CAPABILITIES`, `API_ERROR_PREFIXES` |
| CM-02 | A guard/parity test that fails on drift or on a new instance | the DM-02 tests, `test_ordered_slice_guard`, `test_no_git_state_in_tests`, `test_no_vacuous_assertions`, `test_atomic_writer_guard` |
| CM-03 | Deterministic executor or post-check instead of a prompt instruction | `wall_clock_time`, `weekday_date_mismatches`, `unsupported_key_points`, `streak_claims`, `status_claims`, `claims_pending_card`, visual-intent gate |
| CM-04 | Log-only / shadow mode until precision is measured | review gate, grounding verifier, curation trust ladder |
| CM-05 | Tri-state outcomes: unavailable ≠ zero, with `source`/`reason` | `source=fallback`, `grounding_status`, "not triggered" labels |
| CM-06 | Live-config reads at call time; setters push into live instances | import doctrine case 3, `_live_web_search_managers()` |
| CM-07 | Write-ahead journal, pre-images, staged replacement, unique temp names, undo with explicit neutral values | curation engine, refdocs upload, `atomic_write_json` |
| CM-08 | Survival-minimum floors with a quality margin, budget after floors | `GATE_FORCED_FLOOR_MARGIN`, `MEMORY_TOPUP_FLOOR` |
| CM-09 | Teachers only from independent channels, gated recording, purge scripts | adaptive exemplars, learned relations |
| CM-10 | Chain budgets and exits for derived signals | `TONE_FLOOR_CHAIN_MAX`, `distress_grounding_max` |
| CM-11 | Isolation: test mode, sandbox-only scripts, daemon guard, `DAEMON_TEST_MODE` | conftest fixtures, `generate_test_facts.py --sandbox-dir` |
| CM-12 | Receipts in telemetry and debug for every decision, plus read-only rollups | `gate_reason`, `tone_trigger`, `grounding_*`, `answer_call`, `latency_rollup.py` |
| CM-13 | Docs move with code; doc-claim audit at batch boundaries; generated counts | §3a, `generate_doc_metrics.py`, the 09-10 audit |
| CM-14 | Regression fixtures are the exact live texts against the deployed function | every `test_sepNN_*` file |

## Audit lenses (how past audits were run)

- Six-lens frontier sweep (08-31): new-module wiring · agentic/action stack · handlers+grounding · config consistency · silent-failure sweep · test honesty; every claim verified file:line.
- Runtime-vs-getsource discrimination (08-31 F12): tests calling the deployed function vs tests pinning source text or gated by a disabling fixture.
- Static suite (09-03): ruff, compileall, per-area pytest, vulture, `git diff --check`, `npm run build`.
- Read-only aggregate replay + disposable-store smoke (09-05): `audit_context_budget.py`, `audit_runtime_smoke.py`.
- Matched production log-trace replay (09-05): one `daemon_debug*.log` trace annotated phase by phase.
- Negative-reproduction-before-fix (09-05, 09-09): a regression that fails on the original code for the claimed reason.
- Producer→consumer tracing over real drivers, bounded failure injection, sibling-path checks, reproduction vs observation kept distinct (09-09 audit method).
- AST extraction of test bodies executed against corrupted doubles (09-09 T01).
- Frontend executed outside a browser: `ts.transpileModule` + Node `vm` (09-09 F07/T09).
- Failed-before/passed-after receipts from scratch-copied `git show HEAD:` content, never a checkout (B1–B6).
- Live-turn probes after every deployed fix; retest rounds until the exact failing shape passes (every batch).
- Doc-claim verification by parallel read-only auditors (09-10).

## Coverage review (Codex, 2026-09-10)

Cross-checked this catalog against the incident families and open findings in
`archive/BUG_RETROSPECTIVE_20260715_20260904.md`, both generalization audits, the
09-05 independent/runtime audits, the 09-06 conversation audit, the 09-08 and
09-09 independent audit handoffs, the 09-09 follow-up ledger, and both 09-10
handoffs. The 76 classes cover every repeated mechanism named in those
sources; the remaining one-off mechanisms are retained below rather than
promoted without recurrence evidence.

The calendar forced-action handoff added incidents, not a new mechanism. Its
failures map to BC-04/06/15/21/30/46/48/58/64: missing request anchors, gate
over-fire, producer/consumer vocabulary drift, enum serialization comparison,
proposal lifetime, prompt-only grounding, unsupported completion claims,
sibling-path omissions, and a fake that did not match the real enum contract.
The web-search handoff maps to BC-05/47/72: the only competent classifier was
short-circuited, not-run collapsed into zero results, and the decision had no
receipt. This review updated those incident and closure lines.

The 2026-09-10 evening probe-dump handoff (T1-T6, six turns after the same
day's restart) added incidents to BC-05, BC-06, BC-15, BC-30, BC-46 and BC-58,
and introduced two new mechanisms. BC-73 (an ambiguous short-form token
expanded to an unstated referent via background context — "doc" read as
"doctor") is a resolution-time ambiguity failure distinct from BC-51's
downstream embellishment of a stated fact. BC-74 (a broad continuation/
affirmation arm outranking a narrower explicit-request arm) is an arm-
precedence failure between two individually-correct deterministic matchers,
distinct from BC-15's vocabulary/schema gap and BC-07's probabilistic-override
of a deterministic route. DM-27 (corpus-replay planner canary) was added to
detect the BC-73/BC-51 shape across recorded turns without a live probe.

The same handoff's round-3 retest (T1-T5, 20:56-20:59) added incidents to
BC-15, BC-46, BC-58, BC-64 and BC-73, and introduced two more mechanisms.
BC-75 (a self-authored artifact laundered into evidence via a persistent
store — the model's own unbacked calendar-state claim got written into a
daemon self-note and fed back as trusted context the following turn) is a
write-path provenance failure distinct from BC-48 (a same-turn confabulated
claim, contained to that turn) and BC-28 (a scored/derived signal, not
free text, feeding back). BC-76 (closure by phrase-append) is filed as a
PROCESS class in a new §J, not a runtime failure mechanism: it names the
recurring pattern, across four dated batches (08-15, 08-27, 09-07, 09-10),
of closing a vocabulary-drift incident (BC-15's territory) by appending one
literal phrase to a regex/list instead of adopting one of this project's own
generalized remedies (`docs/archive/GENERALIZATION_AUDIT_20260901.md` §"Remedy
patterns") — this round's own BC-15 fix (A12/A13) is itself an instance,
noted honestly rather than exempted.

A 2026-09-14 session added four mechanisms (§K: BC-80 to BC-83, with BC-79
left unassigned for the earlier of its two claimants), incidents to BC-63 and
BC-70, and one singleton (the `set -e` status capture in `scripts/safe_cmd.sh`).
No scanners were added; that waits for the class-guard re-review.

A 2026-09-22 turn audit (lane GF) added BC-91 (machinery text treated as
content) with three same-day incidents plus a BC-55 function-word incident;
the same-day adversarial review (Codex, then Fable integration) landed DM-38
as a gated scanner (eighth in the policy, contract v2 with the emitter
registry) and DM-39 as an ordinary unit-lane guard, and found that the first
replacement of the calendar corroboration helper had silently regressed the
live shape it was written for (the synthetic live-shaped case is now pinned).

Completeness here means all mechanisms encountered in the cited repository
audits through 2026-09-10 are either classified or listed as a singleton. It
does not claim that unknown production defects have already been enumerated;
new audits still apply the lenses and checklist below.

## Unclassified singletons (one incident, no mechanism family yet)

- Multi-item backend result collapsed to one at the SPA boundary (F07, fixed).
- Server temp filename shown instead of the display name (09-04, fixed via `attachment_display_name`).
- One oversized tool block with no delimiter escapes the cap (INDEPENDENT F5, fixed).
- Parallel-round telemetry join breaks under concurrency (F32).
- Time-blind calendar duplicate pre-flight (F16, policy).
- Asymmetric persisted canonical form for integrated turns (F25, deferred).
- Non-idempotent `label_evidence` at two call sites (09-06, guarded).
- Upload registration before the aggregate size check, no rollback (09-03, fixed).
- Scoped Chroma id assumed globally unique in cross-collection dedup (09-03, fixed).
- Unescaped interpolation into `gr.HTML` (09-03, fixed).
- Debug export re-imported into a session compounds context (09-05, open).
- NetworkX DiGraph keeps one relation per pair (09-03, index-authoritative reads).
- SIGHUP from a dead SSH session killed the idle shutdown (09-07, fixed).
- `config.yaml` comments dropped on every settings save (FOLLOWUPS #4, open).
- Docker path stale (FOLLOWUPS #10, open; also BC-71).
- Repeated final-answer display duplication: investigated, not reproduced (09-05).
- `set -e` exits a shell script at an intended non-zero status, so the branches that handle it never run: in `scripts/safe_cmd.sh`, `result=$(python3 …)` returns the classifier's 1/2 and errexit exits before `CLASSIFY_EXIT=$?`, so the documented unlock and the BLOCKED message never worked (09-14, open; the only `VAR=$?` after a command in a `set -e` script repo-wide; also BC-63).
- Startup side effect runs before the ownership check: log rotation at import vs the single-instance lock (09-19, fixed via `instance_lock_held_by_other`).
- Non-raw string with a bare backslash (`\/`, `\ `) — DeprecationWarning today, SyntaxError later (09-19, two sites fixed; guarded by `tests/unit/test_no_invalid_escape_sequences.py`).
- Deprecated `asyncio.get_event_loop()` used inside a coroutine to fetch the running loop (09-19, six sites moved to `get_running_loop()`; five remain in accepted-debt files).
- A dataclass rebuilt field-by-field drops a field it does not list: `utils/query_checker.py:1222-1234` (`analyze_query_async`'s LLM heavy-topic rebuild of `QueryAnalysis`) omits `is_small_talk`, silently resetting it to False on that path (10-10 intake C2; the planned fix is `dataclasses.replace(analysis, is_heavy_topic=is_heavy)`; no effect observed in Stage 4, open).
- SDK async client not closed when its holder is re-pointed: `models/model_manager.py:677-679` `reinitialize_clients` closes the sync `self.client` but assigns a new `AsyncOpenAI` at `:705` without closing the old `self.async_client` (only `:990` closes one, at shutdown), leaking its httpx pool per wizard key entry (10-10 intake C5; System One client is now retired deterministically via `_retire_system_one_client`; open, fix with the next ModelManager touch).
- YAML 1.1 bare `off`/`on`/`yes`/`no` parsed as booleans where a string enum was meant: `config/schema.py:855-858` (`claim_ledger.reply_check`) and `:866-871` (`decision_model.roles.tone_arbiter`/`heavy_topic`) each carry a `mode="before"` validator mapping False back to "off"; `config/config.yaml:255` documents quoting the role values (10-10 intake C7; two coerced sites now, a bare `on` stays invalid; if a third enum field appears, promote to a class with a schema-wide guard).

## Adding a class — checklist

1. Is it really a new MECHANISM, or a new incident of an existing one? Read the family first.
2. Name it by mechanism, not symptom ("consumer reads what no producer sets", not "web search broken").
3. Two incidents or a strong reason to expect recurrence; otherwise it goes under singletons.
4. Write the Find line as something a cheap agent can run today. Mark `(proposed)` if untested.
5. Name the closure precisely, or write "per-incident". Do not describe a plan as a closure.
6. Set Status honestly. `closed` requires a guard that FAILS on recurrence.
7. Add the ID to the index, to the commit body, and to the changelog line.
