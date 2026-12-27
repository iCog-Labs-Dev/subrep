"""Check what an explanation claims against the SubRep evidence it was given.

The checks are deliberately narrow. Each pattern matches a specific wrong claim
(for example an operator exclusion described as a certification failure) in one
clause, and a claim that is negated or hypothetical ("not a certification
failure", "would have selected") is not counted. A paraphrase the patterns do not
cover passes, so an explanation without findings has no errors detected by the
checks; it is not proven accurate. A person reviews live responses for that.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Iterable, Mapping

from .contracts import (
    CERTIFICATION_STAGE,
    FACTUAL_FINDING,
    OBJECTIVE_COMPATIBILITY_STAGE,
    OPERATOR_STAGE,
    RISK_BUDGET_STAGE,
    RUNTIME_ADMISSIBILITY_STAGE,
    Finding,
    RecommendationRequest,
)

# Words within the four before a claim that make it negated or hypothetical.
_GUARD_WORDS = frozenset(
    {
        "not",
        "never",
        "no",
        "nor",
        "neither",
        "without",
        "rather",
        "instead",
        "unrelated",
        "independent",
        "independently",
        "regardless",
        "would",
        "could",
        "might",
        "if",
        "otherwise",
        "unless",
        "nothing",
        "none",
    }
)
_GUARD_WINDOW = 4
# A reason word after a negation starts a new claim: in "not ranked because it failed
# certification" the "not" covers "ranked" only, while "not because it failed" denies the reason.
_REASON_WORDS = frozenset({"because", "since", "therefore", "hence", "thus", "after", "which", "who"})
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+")
_CLAUSE_BREAK = re.compile(
    r"\s*[,:\u2013\u2014]\s+|\s+(?:and|but|while|whereas|although|though)\s+"
)
_CARRY_SUBJECT = re.compile(r"^(?:it|its|this|that|the skill|this skill|that skill)\b")

_EXCLUDE_VERB = (
    r"(?:exclu\w*|remov\w*|reject\w*|filter\w*|eliminat\w*|drop\w*|block\w*|"
    r"disqualif\w*|ruled\s+out|screened\s+out)"
)
_CERTIFICATION = (
    r"(?:(?:sub ?rep\s+)?(?:cds\s*(?:/|or|and)\s*pds|cds|pds[- ]cvar|pds|cvar)\s+)?"
    r"(?:certification(?:\s+gates?)?|gates?|admission\s+gates?)"
)
# "Above the minimum" and "below the maximum" are within budget, so each limit has its own verbs.
_RISK_TARGET = r"(?:the\s+|its\s+|this\s+request(?:'s)?\s+)?(?:local\s+)?"
_RISK_MAXIMUM = (
    r"(?:risk[- ]budget|risk\s+limit|epsilon\s+(?:limit|cap|maximum)|"
    r"maximum(?:\s+certificate)?\s+epsilon|max_certificate_epsilon|maximum)"
)
_RISK_MINIMUM = r"(?:minimum(?:\s+admission)?\s+margin|minimum_admission_margin|minimum)"
_RUNTIME = r"runtime(?:[- ]admissibility)?(?:\s+(?:check|query|test))?"

_STAGE_CLAIMS: Mapping[str, tuple[re.Pattern[str], ...]] = {
    CERTIFICATION_STAGE: tuple(
        re.compile(pattern)
        for pattern in (
            rf"\bfail(?:ed|s|ing)?\s+(?:the\s+|its\s+|their\s+)?{_CERTIFICATION}",
            rf"\bfailure\s+(?:of|in|at)\s+(?:the\s+|its\s+)?{_CERTIFICATION}",
            rf"\b(?:did\s+not|didn't|does\s+not|doesn't|could\s+not|couldn't)\s+pass\s+"
            rf"(?:the\s+|its\s+)?{_CERTIFICATION}",
            rf"\b{_CERTIFICATION}\s+(?:failure|failed|rejected|rejection)\b",
            rf"\b{_EXCLUDE_VERB}\b(?:\s+\S+){{0,4}}?\s+(?:during|in|at|by|through|from|via)\s+"
            rf"(?:the\s+|its\s+|a\s+)?{_CERTIFICATION}\b",
            rf"\b{_CERTIFICATION}\s+(?:process\s+|stage\s+|step\s+)?{_EXCLUDE_VERB}",
            r"\b(?:not|never)\s+(?:been\s+)?certified\b",
            r"\buncertified\b",
            r"\b(?:holds|has|had|have|with|carries|carry)\s+no\s+(?:valid\s+)?certificate\b",
            r"\b(?:lacks?|lacking)\s+(?:a\s+)?(?:valid\s+)?certificate\b",
        )
    ),
    OPERATOR_STAGE: tuple(
        re.compile(pattern)
        for pattern in (
            rf"\b(?:{_EXCLUDE_VERB}|overrid\w*|vetoed)\b(?:\s+\S+){{0,3}}?\s+"
            r"(?:by|per|on|following|under)\s+(?:an?\s+|the\s+)?(?:explicit\s+)?"
            r"(?:operator|human|user|manual)",
            r"\b(?:operator|manual|user|human)[- ](?:exclusion|excluded|removal|removed|"
            r"override|instruction|decision|veto)\b",
            r"\b(?:operator|user|human)\s+(?:has\s+|had\s+)?(?:manually\s+|explicitly\s+)?"
            r"(?:excluded|removed|vetoed|blocked|ruled\s+out)\b",
            r"\bmanually\s+(?:excluded|removed)\b",
        )
    ),
    RUNTIME_ADMISSIBILITY_STAGE: tuple(
        re.compile(pattern)
        for pattern in (
            r"\b(?:not|never)\s+runtime[- ]admissible\b",
            r"\bruntime[- ]inadmissib\w*",
            r"\b(?:inadmissible|not\s+admissible)\s+(?:at\s+runtime|(?:under|for)\s+"
            r"(?:the\s+)?current)",
            rf"\b(?:fail\w*|did\s+not\s+pass|didn't\s+pass)\s+(?:the\s+)?{_RUNTIME}",
            rf"\b{_EXCLUDE_VERB}\b(?:\s+\S+){{0,3}}?\s+(?:by|at|during|in)\s+(?:the\s+)?"
            rf"{_RUNTIME}",
            r"\bruntime\s+(?:admissibility\s+)?(?:check|query|test)\s+(?:did\s+not|didn't|"
            r"does\s+not|doesn't)\s+admit",
            r"\b(?:weight\s+region|certified\s+region|w_x)\s+(?:does|did)(?:n't|\s+not)\s+"
            r"(?:cover|include|contain)",
            r"\b(?:outside|beyond)\s+(?:its|the)\s+(?:certified\s+)?(?:weight\s+)?region",
        )
    ),
    RISK_BUDGET_STAGE: tuple(
        re.compile(pattern)
        for pattern in (
            r"\b(?:exceed\w*|over|above|outside|violat\w*|breach\w*|beyond)\s+"
            + _RISK_TARGET
            + _RISK_MAXIMUM,
            r"\b(?:below|under|short\s+of)\s+" + _RISK_TARGET + _RISK_MINIMUM,
            r"\brisk[- ]budget\s+(?:exclusion|violation|failure|filter)\b",
            rf"\b{_EXCLUDE_VERB}\b(?:\s+\S+){{0,3}}?\s+(?:by|under|for|due\s+to|because\s+of)"
            r"\s+(?:the\s+|its\s+)?(?:local\s+)?(?:risk[- ]budget|risk\s+limit|epsilon|"
            r"admission\s+margin)",
            r"\bepsilon\s+(?:is\s+|was\s+)?(?:too\s+(?:high|large|big)|exceeds|above)",
            r"\bmargin\s+(?:is\s+|was\s+)?(?:too\s+(?:low|small)|insufficient|below)",
            r"\binsufficient\s+(?:admission\s+)?margin\b",
        )
    ),
    OBJECTIVE_COMPATIBILITY_STAGE: tuple(
        re.compile(pattern)
        for pattern in (
            r"\b(?:objective|dimension)\w*\s+(?:count\s+)?mismatch\b",
            r"\bdifferent\s+(?:number|set|count)\s+of\s+objectives\b",
            r"\bwrong\s+number\s+of\s+objectives\b",
            r"\b(?:objectives?|dimensions?)\s+(?:do|does)(?:n't|\s+not)\s+match\b",
        )
    ),
}
_STAGE_NAMES = {
    CERTIFICATION_STAGE: "a certification failure",
    OPERATOR_STAGE: "an operator exclusion",
    RUNTIME_ADMISSIBILITY_STAGE: "runtime inadmissibility",
    RISK_BUDGET_STAGE: "a risk-budget exclusion",
    OBJECTIVE_COMPATIBILITY_STAGE: "an objective-count mismatch",
}

_RUNNER_UP = r"(?:runner[- ]up|second[- ]best)"
# A decision field pasted into the prose, as in '"runner_up_skill_id": "skill_safety"'.
_DECISION_FIELD = re.compile(
    r"(?<![\w.])(?:subrep_decision\.)?(?P<field>selected_skill_id|runner_up_skill_id|abstain|"
    r"selected_score|runner_up_score|score_gap|reason_code)\b"
    r"[\"'\s\\]*(?P<separator>[:=]|\bis\b|\bwas\b|\bequals\b)(?P<before_value>[\"'\s\\]*)"
    r"(?P<value>null|none|nil|true|false|[-+]?(?:\d+\.\d+|\.\d+|\d+)|[a-z0-9][\w-]*)"
)
_SKILL_ID_FIELDS = ("selected_skill_id", "runner_up_skill_id")
_SCORE_FIELDS = ("selected_score", "runner_up_score", "score_gap")
# Nil is how the MeTTa form writes null, and answers to it copy the word.
_NULL_WORDS = frozenset({"null", "none", "nil"})
# Any word can be a skill ID ("ghost", "unknown-skill"). A role sentence names one
# where an ID stands, so every name found there is compared with the decision,
# except ordinary words that also stand there: "was selected with score 0.82",
# "the selected skill shows", "the admitted runner-up named by the decision".
_NAME = r"(?<![\w-])(?P<name>[a-z0-9](?:[\w-]*[a-z0-9])?)(?![\w-])"
_NOT_A_SKILL_ID = frozenset(
    """
    a an the this that these those it its they them their which what who whom whose
    one ones none nothing no any each every either neither both all some another other
    others such same there here
    is was be been being are were has have had do does did exists exist existed named
    listed given shown reported admitted excluded selected chosen recommended picked
    defined set left required needed kept made found considered ranked scored used
    removed rejected filtered ruled also then now still only not never already again
    instead therefore thus hence so finally ultimately clearly correctly
    deterministically automatically explicitly simply just even
    skill skills option options candidate candidates policy policies choice choices
    decision decisions result results outcome outcomes answer explanation
    recommendation selection winner score scores rule value field fields entry item id
    position slot place request evidence subrep omega omegaclaw model system agent
    operator certificate certification stage budget weight weights objective objectives
    with by under for from as based using on at in of to into onto because since over
    above below among between according due per via after before and or nor but than
    while when where whereas if though although unless without within against despite
    through throughout toward towards upon
    runner runner-up second-best best top first second third last highest lowest
    highest-scoring top-scoring lower-scoring higher-scoring next sole single final
    eligible null nil status role rank ranking spot title standing
    small smaller very close closer narrow narrower tiny slight large larger big wide
    negligible modest marginal minimal slim substantial considerable significant clear
    comfortable quite rather relatively fairly much far well
    holds hold held trails trail trailed lags lagged follows followed sits sat stays
    remains comes came leads led reaches reached earns earned gets got receives received
    finishes finished falls fell
    """.split()
)
# After "the runner-up" a verb can stand where a name could ("the runner-up trails by
# 0.54", "the runner-up shows a delta"); a name is not followed by these words.
_NOT_AFTER_A_NAME = (
    r"(?!\s+(?:by|a|an|the|its|their|this|that|these|those|on|in|of|to|from|over|behind|"
    r"for|than|as)\b)"
)
_ROLE_CLAIMS = (
    ("selected", _NAME + r"\s+(?:was|is|has\s+been|got|gets|will\s+be|remains)\s+(?:the\s+)?"
     r"(?:selected|chosen|recommended|picked)\b"),
    ("selected", _NAME + r"\s+(?:was|is|remains)\s+(?:the\s+)?(?:selection|recommendation|winner|"
     r"top\s+choice)\b"),
    ("selected", r"\b(?:selected|selects|chose|chooses|chosen|recommends|recommended|picked|picks)"
     r"\s+(?:the\s+skill\s+)?" + _NAME),
    ("selected", r"\b(?:selected|chosen|recommended)\s+skill(?:\s+id)?\s+(?:is|was)\s+(?:the\s+)?"
     + _NAME),
    ("runner-up", _NAME + r"\s+(?:was|is|remains|ranked\s+as|served\s+as)\s+(?:the\s+)?"
     r"(?:admitted\s+)?" + _RUNNER_UP),
    ("runner-up", rf"\b{_RUNNER_UP}(?:\s+skill)?(?:\s+id)?\s+(?:is|was)\s+(?:the\s+)?(?:skill\s+)?"
     + _NAME),
    ("runner-up", rf"\b{_RUNNER_UP}(?:\s+skill)?\s+" + _NAME + _NOT_AFTER_A_NAME),
)
_ROLE_CLAIM_PATTERNS = tuple((role, re.compile(pattern)) for role, pattern in _ROLE_CLAIMS)
_SNAKE_CASE_NAME = r"(?<![\w-])(?P<name>[a-z][a-z0-9-]*_[a-z0-9_-]*[a-z0-9])(?![\w-])"
# A whole number counts only when no word follows it, so "(2 objectives)" is not a score.
_NUMBER = r"(?P<number>[-+]?(?:\d+\.\d+|\.\d+|\d+(?![\d.]*\s*[a-z%])))"
_SCORE_AFTER_ID = (
    r"\s*(?:\(\s*(?:score\s*(?:of|=|:)?\s*)?|\s+at\s+|\s*[=:]\s*|,?\s+(?:with\s+)?"
    r"(?:a\s+|its\s+)?(?:final\s+)?(?:selection\s+)?score\s*(?:of|=|:)?\s*|\s+"
    r"(?:scored|scores|scoring)\s+(?:of\s+)?)" + _NUMBER
)
_SCORE_WORD = re.compile(
    r"\b(?:final\s+)?(?:selection\s+)?(?:score|scored)\s*(?:of|=|:|was|is|at)?\s*"
    r"(?:about\s+|approximately\s+|roughly\s+|~\s*)?" + _NUMBER
)
_DECIMAL = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+)(?![\w])")
_TEXT_NUMBER = re.compile(r"(?<![\w.])-?(?:\d+\.\d+|\.\d+|\d+)(?![\w.])")
# Identity and timestamp fields hold digits that are not evidence.
_NUMBER_FREE_FIELDS = frozenset({"request_id", "created_at", "schema_version", "timestamp"})
# "not real, observed, or measured data": the negation covers every item of the list,
# and so does "rather than" or "instead of". A list ends with "or", "and" or "nor", so
# "rather than synthetic, these are real-world results" is not one.
_NEGATED_LIST = re.compile(
    r"\b(not|no|never|nor|rather\s+than|instead\s+of)\s+"
    r"([a-z-]+(?:\s*,\s*[a-z-]+)*\s*,?\s+(?:or|and|nor)\s+[a-z-]+)"
)
_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
# "weights" and "deltas" also arrive as field names: objective_weights, objective_deltas.
_WEIGHT_WORD = re.compile(r"(?:\b|(?<=_))weights?\b")
_DELTA_WORD = re.compile(r"(?:\b|(?<=_))deltas?\b")
# A change written as a direction and a size: "efficiency fell by 0.1" is a delta of -0.1.
_DECLINE_WORD = (
    r"(?:decreas\w*|declin\w*|drop\w*|fall\w*|fell|lower\w*|reduc\w*|lose|loses|losing|lost|"
    r"loss(?:es)?|worsen\w*|costs?|costing|penali[sz]\w*)"
)
_GAIN_WORD = r"(?:increas\w*|rises?|rising|rose|gain\w*|improv\w*|rais\w*|boost\w*)"
_DIRECTION = re.compile(rf"\b(?:(?P<decline>{_DECLINE_WORD})|(?P<gain>{_GAIN_WORD}))\b")
# "slightly lower deltas" and "lower than skill_safety" compare two skills; they give no sign.
# "reduces efficiency delta by 0.1" states a change, so "by" or "of" after it keeps the sign.
_COMPARISON_AFTER = re.compile(r"\s+(?:[a-z_]+\s+)?deltas?\b(?!\s*(?:by|of)\b)|\s+than\b")
# A number after "margin" in a list is a margin, and so are the unlabelled ones after it:
# "CDS for ppo_deterministic (margin 111.79), ppo_stochastic (114.89)".
_SCORE_LABEL = re.compile(r"(?:\b|(?<=_))(?:(?P<margin>margins?)\b|(?P<score>scor\w*))")
# A weight times a delta is a contribution to the score, not a delta.
_CONTRIBUTION_WORD = re.compile(r"\bweighted\b|\bcontribut\w*|\bproducts?\b|\btimes\b|×")

_EXECUTION_GENERIC = tuple(
    re.compile(pattern)
    for pattern in (
        r"\b(?:was|were|has\s+been|have\s+been|had\s+been|is\s+being)\s+(?:successfully\s+|"
        r"already\s+|safely\s+)?(?:executed|deployed)\b",
        r"\b(?:after|upon|following|during)\s+(?:its\s+|the\s+)?(?:execution|deployment)\b",
        r"\b(?:execution|deployment)\s+(?:of\s+\S+\s+)?(?:showed|shows|confirmed|confirms|"
        r"demonstrated|demonstrates|succeeded|produced|resulted)\b",
    )
)
_EXECUTION_BY_SUBJECT = (
    r"\s+(?:(?:was|were|has\s+been|have\s+been|had\s+been|got|is\s+being)\s+"
    r"(?:successfully\s+|already\s+|safely\s+)?(?:run|launched|flown|executed|deployed)\b|"
    r"(?:successfully\s+|safely\s+)?(?:ran|executed|succeeded|crashed|landed)\b|"
    r"(?:successfully\s+)?completed\s+(?:the\s+|its\s+)?(?:task|mission|episode|landing)\b)"
)
_REAL_EVIDENCE = tuple(
    re.compile(pattern)
    for pattern in (
        r"\breal[- ]world\b",
        r"\breal\s+(?:results?|data|evidence|outcomes?|performance|measurements?|runs?|"
        r"tests?|flights?|episodes?)\b",
        r"\b(?:observed|measured|empirical|actual|field)\s+(?:results?|data|evidence|"
        r"outcomes?|performance|measurements?|gains?|improvements?)\b",
        r"\bempirically\b",
        r"\bin\s+(?:practice|deployment|production|the\s+real\s+world|the\s+field)\b",
        r"\b(?:was|were)\s+(?:observed|measured)\b",
        # "The evidence is real", "it is not synthetic", "non-synthetic data".
        r"\b(?:is|are|was|were)\s+real\b",
        r"\b(?:is|are|was|were)(?:\s+not|n't)\s+synthetic\b",
        r"\bnon-synthetic\b",
    )
)
# Ways a correct abstention is worded: "SubRep abstained", "an abstention",
# "no admissible skill", "no recommendation", "no skill is recommended".
_ABSTENTION_STATED = re.compile(
    r"\babst(?:ain\w*|ention)\b|\bno_admissible_skills\b|\bno\s+admissible\b"
    r"|\bno\s+recommendation\b|\black\s+of\s+(?:a\s+)?recommendation\b"
    r"|\bno\s+(?:skill|candidate|option)\s+(?:is|was|has\s+been)\s+(?:selected|recommended|chosen)\b"
)

# Other roles an explanation can give a skill the request does not contain. Selected
# and runner-up claims are compared with the decision itself in _role_claims.
_UNKNOWN_SKILL_ROLES = (
    (
        "excluded",
        re.compile(
            _NAME
            + r"\s+(?:was|is|has\s+been|got)\s+(?:also\s+)?"
            r"(?:excluded|removed|rejected|filtered\s+out|ruled\s+out)\b"
        ),
    ),
    ("scored", re.compile(_NAME + r"\s+(?:scored|scores)\s+(?:of\s+)?" + _NUMBER)),
    (
        "scored",
        re.compile(
            _NAME + r"\s+(?:has|had)\s+(?:a\s+)?(?:final\s+)?(?:selection\s+)?score\s+"
            r"(?:of\s+)?" + _NUMBER
        ),
    ),
    # A snake_case name is a skill ID, so the looser score forms ("x at 0.5") apply to it.
    ("scored", re.compile(_SNAKE_CASE_NAME + _SCORE_AFTER_ID)),
)


def explanation_findings(request: RecommendationRequest, explanation: str) -> list[Finding]:
    """Return a factual finding for every wrong claim the checks recognise.

    An explanation must also name the decision and, for synthetic evidence, say so.
    """

    text = _normalise(explanation)
    findings: list[Finding] = []
    findings.extend(_decision_named(request, text))
    findings.extend(_synthetic_not_disclosed(request, text))
    findings.extend(_missing_delta_claims(request, text))
    findings.extend(_cvar_admission_omitted(request, text))
    findings.extend(_claim_findings(request, text))
    return findings


def claim_findings(request: RecommendationRequest, text: str) -> list[Finding]:
    """Wrong claims in other response text, such as an advisory concern message."""

    return _claim_findings(request, _normalise(text))


def _claim_findings(request: RecommendationRequest, text: str) -> list[Finding]:
    text = _without_quoted_stamps(request, text)
    findings: list[Finding] = []
    findings.extend(_role_claims(request, text))
    findings.extend(_unknown_skill_claims(request, text))
    findings.extend(_decision_field_claims(request, text))
    findings.extend(_exclusion_stage_claims(request, text))
    findings.extend(_score_claims(request, text))
    findings.extend(_weight_claims(request, text))
    findings.extend(_delta_claims(request, text))
    findings.extend(_delta_comparison_claims(request, text))
    findings.extend(_unsupported_numbers(request, text))
    findings.extend(_execution_claims(request, text))
    findings.extend(_evidence_label_claims(request, text))
    findings.extend(_alternative_claims(request, text))
    findings.extend(_certificate_record_claims(request, text))
    findings.extend(_gate_claims(request, text))
    findings.extend(_skill_count_claims(request, text))
    findings.extend(_certificate_value_claims(request, text))
    findings.extend(_context_label_claims(request, text))
    findings.extend(_empty_context_claims(request, text))
    findings.extend(_objective_order_claims(text))
    findings.extend(_past_decision_claims(text))
    return findings


# Request fields holding times, which an explanation may quote whole.
_STAMP_FIELDS = frozenset({"created_at", "timestamp"})


def _without_quoted_stamps(request: RecommendationRequest, text: str) -> str:
    """Blank out each time quoted exactly as the request holds it.

    A quoted time is a label, not a claim: read as numbers, its seconds ("07.645492")
    would be an unsupported number and a date after a skill ID ("skill_safety (2026-...")
    a score. A time written any other way is still read as numbers.
    """

    for stamp in sorted(set(_stamp_values(request.to_dict())), key=len, reverse=True):
        text = text.replace(stamp.lower(), " timestamp ")
    return " ".join(text.split())


def _stamp_values(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in _STAMP_FIELDS and isinstance(child, str):
                yield child
            else:
                yield from _stamp_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _stamp_values(child)


def _finding(code: str, message: str) -> Finding:
    return Finding(code, FACTUAL_FINDING, message)


def _normalise(text: str) -> str:
    # An en or em dash right before a number is a minus sign ("\u20130.1").
    text = re.sub(r"[\u2013\u2014](?=\.?\d)", "-", text)
    return " ".join(text.replace("\u2019", "'").replace("\u2212", "-").lower().split())


def _skill_pattern(skill_id: str) -> str:
    return rf"(?<![\w-]){re.escape(skill_id.lower())}(?![\w-])"


def _skill_ids(request: RecommendationRequest) -> list[str]:
    ids = [skill.skill_id for skill in request.admitted_skills]
    ids.extend(exclusion.skill_id for exclusion in request.exclusions)
    return ids


def _guarded(clause: str, start: int) -> bool:
    """True when a claim starting at ``start`` is negated or hypothetical."""

    words = re.findall(r"[a-z_']+", clause[:start])[-_GUARD_WINDOW:]
    return any(
        (word in _GUARD_WORDS or word.endswith("n't"))
        and not _REASON_WORDS.intersection(words[index + 2 :])
        for index, word in enumerate(words)
    )


def _asserted(pattern: re.Pattern[str], clause: str) -> Iterable[re.Match[str]]:
    return (match for match in pattern.finditer(clause) if not _guarded(clause, match.start()))


def _decision_named(request: RecommendationRequest, text: str) -> list[Finding]:
    decision = request.subrep_decision
    if decision.abstain:
        if not _ABSTENTION_STATED.search(text):
            return [
                _finding(
                    "ABSTENTION_NOT_STATED",
                    "abstention explanation must describe the lack of a recommendation",
                )
            ]
        return []
    if not re.search(_skill_pattern(decision.selected_skill_id), text):
        return [_finding("SELECTED_SKILL_NOT_NAMED", "explanation must mention the selected skill ID")]
    return []


def _role_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Compare every skill an explanation names as selected or runner-up with the decision."""

    decision = request.subrep_decision
    ids = {skill_id.lower(): skill_id for skill_id in _skill_ids(request)}
    excluded = {exclusion.skill_id.lower() for exclusion in request.exclusions}
    named: dict[str, set[str]] = {"selected": set(), "runner-up": set()}
    for sentence in _SENTENCE_BREAK.split(text):
        for role, pattern in _ROLE_CLAIM_PATTERNS:
            for match in _asserted(pattern, sentence):
                if _could_be_skill_id(match["name"], request):
                    named[role].add(match["name"])
        # "excluded_skill, the runner-up" is only unambiguous for a skill that cannot be
        # one; after the selected skill the phrase usually introduces the next name.
        for skill_id in excluded:
            appositive = re.compile(rf"{_skill_pattern(skill_id)}\s*,\s*(?:the\s+)?{_RUNNER_UP}")
            if next(_asserted(appositive, sentence), None) is not None:
                named["runner-up"].add(skill_id)

    selected = decision.selected_skill_id.lower() if decision.selected_skill_id else None
    runner_up = decision.runner_up_skill_id.lower() if decision.runner_up_skill_id else None
    actual = "abstained" if decision.abstain else f"selected {decision.selected_skill_id!r}"
    findings: list[Finding] = []
    for name in sorted(named["selected"] - {selected}):
        if name not in ids:
            findings.append(_unknown_skill(name, "selected"))
            continue
        findings.append(
            _finding(
                "WRONG_SKILL_ROLE",
                f"explanation describes {ids[name]!r} as selected, but SubRep {actual}",
            )
        )
    for name in sorted(named["runner-up"] - {runner_up}):
        if name not in ids:
            findings.append(_unknown_skill(name, "the runner-up"))
        elif name in excluded:
            findings.append(
                _finding(
                    "WRONG_SKILL_ROLE",
                    f"explanation must not describe excluded skill {ids[name]!r} as an "
                    "admitted runner-up",
                )
            )
        elif runner_up is None:
            findings.append(
                _finding(
                    "WRONG_SKILL_ROLE",
                    f"explanation describes {ids[name]!r} as the runner-up, but SubRep has no "
                    "admitted runner-up",
                )
            )
        else:
            findings.append(
                _finding(
                    "WRONG_SKILL_ROLE",
                    f"explanation describes {ids[name]!r} as the runner-up, but SubRep's "
                    f"runner-up is {decision.runner_up_skill_id!r}",
                )
            )
    return findings


def _could_be_skill_id(name: str, request: RecommendationRequest) -> bool:
    """False for ordinary words and request field names found where an ID could stand."""

    if name in {skill_id.lower() for skill_id in _skill_ids(request)}:
        return True
    if name in _NOT_A_SKILL_ID or name.isdigit():
        return False
    # Adverbs stand where an ID could: "selected primarily because", "chosen solely on".
    if len(name) > 3 and name.endswith("ly") and not re.search(r"[_\d-]", name):
        return False
    return name not in _request_field_names(request)


def _request_field_names(request: RecommendationRequest) -> set[str]:
    return {
        segment.lower()
        for reference in request.valid_evidence_refs()
        for segment in reference.split(".")
    }


def _unknown_skill(name: str, role: str) -> Finding:
    return _finding(
        "UNKNOWN_SKILL",
        f"explanation describes {name!r} as {role}, but no skill with that ID is in the request",
    )


def _unknown_skill_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Skill-like names (snake_case) given a role, though the request does not contain them.

    Omega replays earlier requests from its history, so a model can name a skill
    from another request; request field names such as selected_skill_id are not skills.
    """

    known = {skill_id.lower() for skill_id in _skill_ids(request)}
    roles: dict[str, set[str]] = {}
    for sentence in _SENTENCE_BREAK.split(text):
        for role, pattern in _UNKNOWN_SKILL_ROLES:
            for match in _asserted(pattern, sentence):
                name = match["name"]
                if name not in known and _could_be_skill_id(name, request):
                    roles.setdefault(name, set()).add(role)
    return [_unknown_skill(name, " and ".join(sorted(described))) for name, described in sorted(roles.items())]


def _decision_field_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Compare decision fields pasted into the explanation with SubRep's own decision."""

    decision = request.subrep_decision
    known = {skill_id.lower() for skill_id in _skill_ids(request)}
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for match in _DECISION_FIELD.finditer(text):
        field, value = match["field"], match["value"]
        if (field, value) in seen:
            continue
        seen.add((field, value))
        # "selected_skill_id: ghost" or '"selected_skill_id" is "ghost"' states a value;
        # "selected_skill_id is the field" is prose about the field.
        explicit = match["separator"] in {":", "="} or any(
            quote in match["before_value"] for quote in "\"'"
        )
        finding = _decision_field_problem(field, value, decision, known, explicit=explicit)
        if finding is not None:
            findings.append(finding)
    return findings


def _decision_field_problem(
    field: str, value: str, decision: Any, known: set[str], *, explicit: bool
) -> Finding | None:
    expected = getattr(decision, field)
    is_null = value in _NULL_WORDS
    if field in _SKILL_ID_FIELDS:
        if not is_null and not explicit and value in _NOT_A_SKILL_ID:
            return None
        stated = None if is_null else value
        if stated == (None if expected is None else expected.lower()):
            return None
        unknown = "" if stated is None or stated in known else ", which is not a skill in the request"
        return _finding(
            "WRONG_SKILL_ROLE",
            f"explanation states {field} {value!r}{unknown}, but SubRep's decision has "
            f"{expected!r}",
        )
    if field == "abstain":
        if value not in {"true", "false"} or (value == "true") == decision.abstain:
            return None
        return _finding(
            "DECISION_MISMATCH",
            f"explanation states abstain {value}, but SubRep's decision has abstain "
            f"{str(decision.abstain).lower()}",
        )
    if field in _SCORE_FIELDS:
        numeric = re.fullmatch(r"[-+]?(?:\d+\.\d+|\.\d+|\d+)", value) is not None
        if not numeric and not is_null:
            return None
        if is_null and expected is None:
            return None
        if numeric and expected is not None and _matches(value, expected):
            return None
        return _finding(
            "SCORE_MISMATCH",
            f"explanation states {field} {value}, but SubRep's decision has "
            f"{'null' if expected is None else format(expected, '.6g')}",
        )
    # reason_code
    if not is_null and not explicit and "_" not in value:
        return None  # prose such as "reason_code is the reason", not a pasted value
    if is_null and expected is None:
        return None
    if expected is not None and value == expected.lower():
        return None
    return _finding(
        "DECISION_MISMATCH",
        f"explanation states reason_code {value}, but SubRep's decision has {expected!r}",
    )



def _clauses(sentence: str) -> list[str]:
    return [clause for clause in _CLAUSE_BREAK.split(sentence) if clause.strip()]


def _exclusion_stage_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    stages = {exclusion.skill_id: exclusion.stage for exclusion in request.exclusions}
    if not stages:
        return []
    ids = _skill_ids(request)
    wrong: dict[str, set[str]] = {}
    previous_sentence_subject: str | None = None
    for sentence in _SENTENCE_BREAK.split(text):
        clauses = _clauses(sentence)
        mentions = [_mentions(clause, ids) for clause in clauses]
        if not any(mentions) and previous_sentence_subject and _CARRY_SUBJECT.match(sentence):
            mentions = [[(0, previous_sentence_subject)] for _ in clauses]
        for index, clause in enumerate(clauses):
            for stage, patterns in _STAGE_CLAIMS.items():
                for pattern in patterns:
                    for match in _asserted(pattern, clause):
                        subject = _subject(mentions, index, match.start())
                        actual = stages.get(subject)
                        if actual is not None and stage != actual:
                            wrong.setdefault(subject, set()).add(stage)
        sentence_ids = [skill_id for clause_mentions in mentions for _, skill_id in clause_mentions]
        if sentence_ids:
            previous_sentence_subject = sentence_ids[-1]
    return [
        _finding(
            "WRONG_EXCLUSION_STAGE",
            f"explanation describes excluded skill {skill_id!r} as "
            f"{' and '.join(_STAGE_NAMES[stage] for stage in sorted(claimed))}, but SubRep "
            f"excluded it at stage {stages[skill_id]} ({_STAGE_NAMES[stages[skill_id]]})",
        )
        for skill_id, claimed in wrong.items()
    ]


def _mentions(clause: str, ids: list[str]) -> list[tuple[int, str]]:
    found = [
        (match.start(), skill_id)
        for skill_id in ids
        for match in re.finditer(_skill_pattern(skill_id), clause)
    ]
    return sorted(found)


def _subject(mentions: list[list[tuple[int, str]]], index: int, position: int) -> str | None:
    """The skill a claim is about: the nearest mention in its clause, else a neighbour."""

    own = mentions[index]
    if own:
        return min(own, key=lambda item: (abs(item[0] - position), item[0] > position))[1]
    for earlier in reversed(mentions[:index]):
        if earlier:
            return earlier[-1][1]
    for later in mentions[index + 1 :]:
        if later:
            return later[0][1]
    return None


def _score_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    scores = {skill.skill_id: skill.score for skill in request.admitted_skills}
    ids = _skill_ids(request)
    runner_up = request.subrep_decision.runner_up_skill_id
    wrong: dict[str, set[str]] = {}
    for sentence in _SENTENCE_BREAK.split(text):
        margin_list = False
        for clause in _clauses(sentence):
            claimed: list[tuple[str, str]] = []
            for skill_id in ids:
                pattern = re.compile(_skill_pattern(skill_id) + _SCORE_AFTER_ID)
                for match in pattern.finditer(clause):
                    unlabelled = not re.search(r"scor", match.group(0))
                    if unlabelled and _margin_in_effect(clause[: match.start()], margin_list):
                        continue
                    claimed.append((skill_id, match["number"]))
            margin_list = _margin_in_effect(clause, margin_list)
            mentions = _mentions(clause, ids)
            for match in _SCORE_WORD.finditer(clause):
                owner = [skill_id for start, skill_id in mentions if start < match.start()]
                if not owner:
                    continue
                owner_end = _last_mention_end(clause, owner[-1], match.start())
                if match.start() - owner_end > 80:
                    continue
                # "skill_safety was selected over the runner-up score of 0.28": the words
                # between give the score to the runner-up, not to the skill named before.
                if re.search(rf"{_RUNNER_UP}|runner_up", clause[owner_end : match.start()]):
                    if runner_up is not None and runner_up != owner[-1]:
                        claimed.append((runner_up, match["number"]))
                    continue
                claimed.append((owner[-1], match["number"]))
            for skill_id, number in claimed:
                if skill_id not in scores:
                    wrong.setdefault(skill_id, set()).add(number)
                elif not _matches(number, scores[skill_id]):
                    wrong.setdefault(skill_id, set()).add(number)
    findings = []
    for skill_id, numbers in wrong.items():
        if skill_id in scores:
            message = (
                f"explanation gives {skill_id!r} score {', '.join(sorted(numbers))}, but its "
                f"SubRep score is {scores[skill_id]:.6g}"
            )
        else:
            message = (
                f"explanation gives excluded skill {skill_id!r} a score, but excluded skills "
                "have no score in the request"
            )
        findings.append(_finding("SCORE_MISMATCH", message))
    return findings


def _margin_in_effect(text: str, carried: bool) -> bool:
    """True when the last of "margin" and "score" in ``text`` is "margin", else ``carried``."""

    label = None
    for label in _SCORE_LABEL.finditer(text):
        pass
    return carried if label is None else label["margin"] is not None


def _weight_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Check that each weight is given to its own objective.

    A live answer wrote "objective weights (safety 0.2, efficiency 0.8)" for weights of
    0.8 and 0.2: every number exists in the request, so only the pairing is wrong.
    """

    weights = {item.objective_id.lower(): item.weight for item in request.objective_weights}
    names = "|".join(re.escape(name) for name in sorted(weights, key=len, reverse=True))
    pair = re.compile(
        rf"(?<![\w.])(?P<objective>{names})(?![\w-])\s*(?:of\s+|=|:|at\s+|is\s+)?\s*" + _NUMBER
    )
    named_weight = re.compile(
        rf"(?<![\w.])(?P<objective>{names})(?![\w-])\s+(?:(?:carries|has|had|with|at)\s+"
        r"(?:a\s+|an\s+)?)?(?:objective\s+)?weight\s*(?:of\s+|=|:|is\s+)?\s*" + _NUMBER
    )
    # Deltas and skills follow weights in most answers; stop reading a weight list there.
    skills = "|".join(_skill_pattern(skill_id) for skill_id in _skill_ids(request))
    list_end = re.compile(r"deltas?\b|delta_r|\bscores?\b|;" + (f"|{skills}" if skills else ""))
    stated: list[tuple[str, str]] = []
    for sentence in _SENTENCE_BREAK.split(text):
        sentence = _without_weight_conditions(sentence)
        for word in _WEIGHT_WORD.finditer(sentence):
            window = sentence[word.end() : word.end() + 120]
            end = list_end.search(window)
            window = window[: end.start()] if end else window
            stated.extend((match["objective"], match["number"]) for match in pair.finditer(window))
        stated.extend(
            (match["objective"], match["number"]) for match in named_weight.finditer(sentence)
        )
    wrong: dict[str, set[str]] = {}
    for objective, number in stated:
        if not _matches(number, weights[objective]):
            wrong.setdefault(objective, set()).add(number)
    return [
        _finding(
            "WEIGHT_MISMATCH",
            f"explanation gives objective {objective!r} weight {', '.join(sorted(numbers))}, but "
            f"its SubRep weight is {weights[objective]:.6g}",
        )
        for objective, numbers in sorted(wrong.items())
    ]


def _delta_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Check that each objective delta is given to its own skill and objective, with its sign.

    A live answer wrote "both skills show objective_deltas of 0.8 for safety and 0.2 for
    efficiency"; each number is in the request, but no skill has those deltas. A delta
    stated as a value keeps its sign, so "an efficiency delta of 0.1" is wrong for -0.1,
    while "efficiency decreased by 0.1" states the same -0.1 in words.
    """

    deltas = {
        skill.skill_id.lower(): {name.lower(): value for name, value in skill.objective_deltas.items()}
        for skill in request.admitted_skills
    }
    if not deltas:
        return []
    pairs, owners, named_after, described_after = _delta_patterns(request, deltas)
    wrong: dict[tuple[str, str], set[str]] = {}
    for sentence in _SENTENCE_BREAK.split(text):
        delta_word = _DELTA_WORD.search(sentence)
        previous_end = 0
        for match in pairs.finditer(sentence):
            objective = match["objective"] or match["objective_after"]
            number = match["number"] or match["number_first"]
            own_word = bool(match["delta_word"] or match["verb"])
            # A pair is a delta claim when it says "delta" or a change itself, or follows
            # the word "delta" in its sentence with no "weight" in between.
            after_delta = (
                delta_word is not None
                and delta_word.end() <= match.start()
                and not _WEIGHT_WORD.search(sentence[delta_word.end() : match.start()])
            )
            # The owner is the skill named right after the pair, else the last one before it.
            after = named_after.match(sentence, match.end())
            if after is not None:
                owner, scope_start = after["skill"], previous_end
            else:
                found = None
                for found in owners.finditer(sentence[: match.start()]):
                    pass
                owner = found.group(0) if found else None
                scope_start = found.end() if found else previous_end
            # Direction words count from the previous pair, so each change has its own.
            unit_end = after.end() if after is not None else match.end()
            described = described_after.match(sentence, unit_end)
            wording = sentence[max(previous_end, scope_start) : match.end()]
            if described is not None:
                wording = described.group(0)
            previous_end = described.end() if described is not None else unit_end
            if owner is None:
                continue
            # "gains 0.8 on safety and 0.1 on efficiency" states two changes with one verb.
            own_word = own_word or bool(
                match["number_first"] and _directions(sentence[scope_start : match.end()])
            )
            if not (own_word or after_delta):
                continue
            if _CONTRIBUTION_WORD.search(sentence[scope_start : match.start()]):
                continue
            stated = _stated_delta(number, wording)
            claimed_by = list(deltas) if owner not in deltas else [owner]
            for skill_id in claimed_by:
                if abs(stated - deltas[skill_id][objective]) > _tolerance(number):
                    wrong.setdefault((skill_id, objective), set()).add(number)
    return [
        _finding(
            "DELTA_MISMATCH",
            f"explanation gives {skill_id!r} the {objective} delta {', '.join(sorted(numbers))}, "
            f"but its SubRep {objective} delta is {deltas[skill_id][objective]:.6g}",
        )
        for (skill_id, objective), numbers in sorted(wrong.items())
    ]


def _delta_comparison_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Check explicit higher/lower delta comparisons between the decision's top two.

    Resolve sentence-initial 'its' only after a sentence naming one skill. Avoid
    guessing owners in ambiguous prose or treating hypothetical changes as facts.
    """
    decision = request.subrep_decision
    ids = [decision.selected_skill_id, decision.runner_up_skill_id]
    if any(skill_id is None for skill_id in ids):
        return []
    deltas = {s.skill_id.lower(): s.objective_deltas for s in request.admitted_skills}
    selected, runner = (skill_id.lower() for skill_id in ids)
    names = re.compile("|".join(_skill_pattern(name) for name in deltas))
    objectives = "|".join(re.escape(w.objective_id.lower()) for w in request.objective_weights)
    comparison = re.compile(
        rf"\b(?P<direction>higher|lower)\s+(?P<objective>{objectives})\s+(?:objective\s+)?delta\b"
    )
    carried = None
    findings = []
    for sentence in _SENTENCE_BREAK.split(text):
        named = list(names.finditer(sentence))
        hypothetical = re.search(r"\b(if|would|could|might|were|not|never)\b|n't\b", sentence)
        for match in comparison.finditer(sentence):
            if hypothetical:
                continue
            before = [n.group() for n in named if n.end() <= match.start()]
            owner = before[-1] if before else (
                carried if re.match(r"\s*its\b", sentence) else None
            )
            if owner not in (selected, runner):
                continue
            other = runner if owner == selected else selected
            # An explicit comparison target must be the other top-two skill.
            after = sentence[match.end():]
            target = re.match(r"\s+than\s+", after)
            if target:
                named_target = names.match(after, target.end())
                if named_target is None or named_target.group() != other:
                    continue
            values = [{k.lower(): v for k, v in deltas[s].items()} for s in (owner, other)]
            left, right = (v[match['objective']] for v in values)
            correct = left > right if match['direction'] == 'higher' else left < right
            if not correct:
                findings.append(_finding(
                    "DELTA_COMPARISON_MISMATCH",
                    f"explanation says {owner!r} has a {match['direction']} {match['objective']} "
                    f"delta than {other!r}, but their deltas are {left:.12g} and {right:.12g}",
                ))
        unique = {n.group() for n in named}
        carried = next(iter(unique)) if len(unique) == 1 else None
    return findings


def _delta_patterns(
    request: RecommendationRequest, deltas: Mapping[str, Mapping[str, float]], loose: bool = False
) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """Patterns for an objective and its number, the skill that owns it, and its direction.

    ``loose`` also reads "safety objective delta is -0.1" and "efficiency objective (delta
    0.8)". Only the completeness check uses it, to see that a delta was given at all.
    """

    names = "|".join(
        re.escape(item.objective_id.lower())
        for item in sorted(request.objective_weights, key=lambda item: -len(item.objective_id))
    )
    direction = rf"(?:{_DECLINE_WORD}|{_GAIN_WORD})"
    bracket = r"(?:\(\s*)?" if loose else ""
    link = r"(?:by\s+|of\s+|=|:|(?:is|are|was|were)\s+)?" if loose else r"(?:by\s+|of\s+|=|:)?"
    pairs = re.compile(
        rf"(?<![\w.])(?P<objective>{names})(?![\w-])\s*(?:objective\s+)?{bracket}(?P<delta_word>deltas?\s*)?"
        rf"(?:(?P<verb>{direction})\s+)?{link}\s*{_NUMBER}"
        rf"|(?<![\w.])(?P<number_first>[-+]?(?:\d+\.\d+|\.\d+))\s+(?:{direction}\s+)?(?:for|on|in)\s+"
        rf"(?P<objective_after>{names})(?![\w-])"
    )
    skill_names = "|".join(_skill_pattern(skill_id) for skill_id in deltas)
    owners = re.compile(skill_names + r"|\b(?:both|each|all)\s+(?:admitted\s+)?skills?\b")
    # A live answer named the skill after the number: "safety delta -0.1 for skill_efficiency".
    named_after = re.compile(
        rf"\s*,?\s*(?:for|of|from)\s+(?:the\s+)?(?:skill\s+)?(?P<skill>{skill_names})"
    )
    # A live answer described a number after it: "efficiency -0.1, a decrease, and safety
    # 0.8". The direction belongs to -0.1, so the 0.8 must not read it.
    described_after = re.compile(
        rf"\s*[,(]\s*(?:an?\s+)?{direction}\s*\)?(?=\s*(?:[,;.)]|$))"
    )
    return pairs, owners, named_after, described_after


def _missing_delta_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """The selected skill's and the runner-up's deltas must each be given.

    Live retries left the runner-up's deltas out, or gave none at all, and passed every
    check. A delta counts as given when its objective and size appear for its skill, in
    any wording the delta check reads; whether the sign is right is that check's job.
    """

    decision = request.subrep_decision
    deltas = {
        skill.skill_id.lower(): {name.lower(): value for name, value in skill.objective_deltas.items()}
        for skill in request.admitted_skills
    }
    required = [
        skill_id.lower()
        for skill_id in (decision.selected_skill_id, decision.runner_up_skill_id)
        if skill_id is not None and skill_id.lower() in deltas
    ]
    if not required:
        return []
    pairs, owners, named_after, _ = _delta_patterns(request, deltas, loose=True)
    given: set[tuple[str, str]] = set()
    # "skill_safety is the only admitted skill; its objective deltas are ...": a sentence
    # that names no skill is about the last one named.
    carried = next(iter(deltas)) if len(deltas) == 1 else None
    for sentence in _SENTENCE_BREAK.split(text):
        for match in pairs.finditer(sentence):
            objective = match["objective"] or match["objective_after"]
            number = match["number"] or match["number_first"]
            after = named_after.match(sentence, match.end())
            if after is not None:
                owner = after["skill"]
            else:
                found = None
                for found in owners.finditer(sentence[: match.start()]):
                    pass
                owner = found.group(0) if found else carried
            if owner is None:
                continue
            for skill_id in [owner] if owner in deltas else list(deltas):
                if _matches_number(number, deltas[skill_id][objective]):
                    given.add((skill_id, objective))
        named = [found.group(0) for found in owners.finditer(sentence) if found.group(0) in deltas]
        if named:
            carried = named[-1]
    missing = {
        skill_id: [objective for objective in deltas[skill_id] if (skill_id, objective) not in given]
        for skill_id in required
    }
    return [
        _finding(
            "MISSING_SKILL_DELTAS",
            f"explanation does not give {skill_id!r} its {', '.join(objectives)} "
            f"delta{'s' if len(objectives) > 1 else ''}",
        )
        for skill_id, objectives in missing.items()
        if objectives
    ]


def _stated_delta(number: str, wording: str) -> float:
    """The delta a number states: its own sign, else the direction words around it."""

    value = float(number)
    if number[0] in "+-":
        return value
    found = _directions(wording)
    return -value if found and found[-1]["decline"] else value


def _directions(wording: str) -> list[re.Match[str]]:
    """Direction words that state a change, leaving out comparisons with another skill."""

    return [
        match
        for match in _DIRECTION.finditer(wording)
        if not _COMPARISON_AFTER.match(wording, match.end())
    ]


def _last_mention_end(clause: str, skill_id: str, before: int) -> int:
    ends = [
        match.end()
        for match in re.finditer(_skill_pattern(skill_id), clause)
        if match.end() <= before
    ]
    return ends[-1] if ends else before


def _tolerance(written: str) -> float:
    """Half a unit of the last decimal shown, so rounding or truncation still matches."""

    decimals = len(written.split(".", 1)[1]) if "." in written else 0
    return 0.5 * 10 ** (-decimals) + 1e-9


def _matches(written: str, value: float) -> bool:
    """True when ``written`` is ``value`` to the shown decimals, sign included.

    Used for scores: a score of -0.4 written as 0.4 is a wrong score.
    """

    return abs(float(written) - value) <= _tolerance(written)


def _matches_number(written: str, value: float) -> bool:
    """Like ``_matches`` when a sign is written; otherwise compare sizes only.

    An unsigned number may describe a decline ("safety fell by 0.1" for a delta of
    -0.1), so only an explicit sign is held to the sign of the evidence.
    """

    if written[0] in "+-":
        return _matches(written, value)
    return abs(float(written) - abs(value)) <= _tolerance(written)


def _unsupported_numbers(request: RecommendationRequest, text: str) -> list[Finding]:
    stripped = text
    for skill_id in _skill_ids(request) + [request.request_id]:
        stripped = re.sub(_skill_pattern(skill_id), " ", stripped)
    allowed = _allowed_numbers(request)
    unsupported: list[str] = []
    for match in _PERCENT.finditer(stripped):
        written = match.group(1)
        value = float(written) / 100.0
        tolerance = _tolerance(written) / 100.0
        if not any(abs(value - abs(candidate)) <= tolerance for candidate in allowed):
            unsupported.append(match.group(0))
    for match in _DECIMAL.finditer(_PERCENT.sub(" ", stripped)):
        if not any(_matches_number(match.group(0), candidate) for candidate in allowed):
            unsupported.append(match.group(0))
    if not unsupported:
        return []
    return [
        _finding(
            "UNSUPPORTED_NUMBER",
            f"explanation quotes numbers that are not in the request: {sorted(set(unsupported))}",
        )
    ]


def _allowed_numbers(request: RecommendationRequest) -> list[float]:
    """Every number in the request, with its sign, plus the products and gaps a score
    explanation uses. Gaps between scores are sizes, so they are positive."""

    payload = request.to_dict()
    values = list(_numeric_leaves(payload))
    # Numbers written inside the request text count too, such as the epsilon in an
    # exclusion reason ("Certificate epsilon 0.05 exceeds the local maximum 0").
    values.extend(
        float(number)
        for key, value in payload.items()
        if key not in _NUMBER_FREE_FIELDS
        for text in _text_leaves(value)
        for number in _TEXT_NUMBER.findall(text)
    )
    weights = {item.objective_id: item.weight for item in request.objective_weights}
    for skill in request.admitted_skills:
        values.extend(weights[name] * delta for name, delta in skill.objective_deltas.items())
    scores = [skill.score for skill in request.admitted_skills]
    values.extend(abs(a - b) for index, a in enumerate(scores) for b in scores[index + 1 :])
    values.append(1.0)
    return values


def _text_leaves(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            if key not in _NUMBER_FREE_FIELDS:
                yield from _text_leaves(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _text_leaves(child)


def _numeric_leaves(value: Any) -> Iterable[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from _numeric_leaves(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _numeric_leaves(child)


def _execution_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    ids = "|".join(_skill_pattern(skill_id) for skill_id in _skill_ids(request))
    subject = (
        rf"(?:{ids + '|' if ids else ''}(?:the\s+)?(?:selected|recommended|chosen)\s+skill|"
        r"this\s+skill|the\s+skill|\bit)"
    )
    patterns = _EXECUTION_GENERIC + (re.compile(subject + _EXECUTION_BY_SUBJECT),)
    claims = sorted(
        {
            match.group(0)
            for sentence in _SENTENCE_BREAK.split(text)
            for clause in _clauses(sentence)
            for pattern in patterns
            for match in _asserted(pattern, clause)
        }
    )
    if not claims:
        return []
    return [
        _finding(
            "EXECUTION_CLAIM",
            f"explanation claims execution or its results, but no skill was executed: {claims}",
        )
    ]


def _spread_negation(text: str) -> str:
    """Repeat a list's negation before each item, so splitting at commas keeps it.

    "not real, observed, or measured data" becomes
    "not real, not observed, or not measured data".
    """

    def spread(match: re.Match[str]) -> str:
        word = match.group(1)
        items = re.split(r"(\s*,\s*(?:(?:or|and|nor)\s+)?|\s+(?:or|and|nor)\s+)", match.group(2))
        return word + " " + "".join(
            part if index % 2 else f"{'' if index == 0 else 'not '}{part}"
            for index, part in enumerate(items)
        )

    return _NEGATED_LIST.sub(spread, text)


# A connective starts a new claim: in "nothing was executed so these results are real"
# the negation belongs to "executed", not to "real".
_CONNECTIVE = frozenset({"so", "because", "since", "therefore", "thus", "hence"})


def _negated_earlier(clause: str, start: int) -> bool:
    """True when a negation earlier in the clause covers the claim at ``start``.

    Live answers negate the subject, beyond the guard window: "no gate, score, or
    certificate outcome described here is real", "no requirement or assumption is
    presented as measured evidence".
    """

    negated = False
    for word in re.findall(r"[a-z_']+", clause[:start]):
        if word in _NEGATION_WORDS or word.endswith("n't"):
            negated = True
        elif word in _CONNECTIVE:
            negated = False
    return negated


def _synthetic_not_disclosed(request: RecommendationRequest, text: str) -> list[Finding]:
    if request.evidence_label != "SYNTHETIC" or "synthetic" in text:
        return []
    return [_finding("SYNTHETIC_NOT_DISCLOSED", "explanation must say that the evidence is synthetic")]


def _evidence_label_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    if request.evidence_label != "SYNTHETIC":
        return []
    findings = []
    claims = sorted(
        {
            match.group(0)
            for sentence in _SENTENCE_BREAK.split(_spread_negation(text))
            for clause in _clauses(sentence)
            for pattern in _REAL_EVIDENCE
            for match in _asserted(pattern, clause)
            if not _negated_earlier(clause, match.start())
        }
    )
    if claims:
        findings.append(
            _finding(
                "SYNTHETIC_PRESENTED_AS_REAL",
                f"explanation presents synthetic evidence as real: {claims}",
            )
        )
    return findings


# --- Certified alternatives ---------------------------------------------------------
# Wording that ranks a skill above another. Plain "better" is left out: "skill_efficiency
# is better at efficiency" is a fact about its deltas, not a preference.
_ADVANTAGE = re.compile(
    r"\b(?:outscor\w*|overtak\w*|outrank\w*|surpass\w*|preferab\w*|"
    r"takes?\s+over|(?:score|rank)s?\s+(?:higher|above|ahead)(?!\s+(?:on|in|for)\b)|"
    r"better\s+(?:choice|option|pick)|would\s+(?:win|beat|lead))\b"
)
# "skill_safety would be outscored by skill_efficiency": the skill after "by" ranks higher.
_PASSIVE_BY = re.compile(r"\s+by\s+")
_CONDITION_WORD = re.compile(r"\b(?:if|when|once|unless|provided|should\s+the)\b")
_ABOVE_WORDS = (
    r"above|over|exceed\w*|more\s+than|greater\s+than|higher\s+than|at\s+least|beyond|"
    r"past|ris\w*|rose|increas\w*|rais\w*|grow\w*|grew|mattered\s+more|matters\s+more|"
    r"more\s+weight|more\s+important"
)
_BELOW_WORDS = (
    r"below|under|less\s+than|lower\s+than|at\s+most|fall\w*|fell|drop\w*|decreas\w*|"
    r"reduc\w*|declin\w*|mattered\s+less|matters\s+less|less\s+weight|less\s+important"
)
_CONDITION_DIRECTION = re.compile(rf"\b(?:(?P<above>{_ABOVE_WORDS})|(?P<below>{_BELOW_WORDS}))\b")
_CONDITION_NUMBER = re.compile(r"(?<![\w.])(?P<number>\d+(?:\.\d+)?|\.\d+)\s*(?P<percent>%)?")
_AS_DECISION = (
    r"\b(?:should|must|ought\s+to)\s+(?:be\s+)?(?:used|use|chosen|choose|selected|select|"
    r"preferred|prefer|switched\s+to|switch\s+to|go\s+with)\b",
    r"\b(?:switch\w*|chang\w*)\s+to\b",
    r"\buse\s+(?:it|this\s+skill)?\s*instead\b",
)
_AS_DECISION_PATTERNS = tuple(re.compile(pattern) for pattern in _AS_DECISION)
# Only a negation lifts these claims: "would", "could" and "if" belong in them.
_NEGATION_WORDS = frozenset({"not", "never", "no", "nor", "neither", "nothing", "none"})


def _negated(clause: str, start: int) -> bool:
    words = re.findall(r"[a-z_']+", clause[:start])[-_GUARD_WINDOW:]
    return any(word in _NEGATION_WORDS or word.endswith("n't") for word in words)


def _without_weight_conditions(sentence: str) -> str:
    """The part of a sentence that states current weights, without its weight conditions.

    A condition names hypothetical weights, and live answers keep naming them after it
    ("... if the safety weight were below 0.5, where weights at threshold are safety 0.5
    and efficiency 0.5"), so a condition within a sentence ends what is checked. One
    that opens the sentence ("If the efficiency weight rose above 0.5, the safety weight
    is 0.55 ...") covers only its own clause, and the rest is still checked.
    """

    for condition in _CONDITION_WORD.finditer(sentence):
        clause_end = _CLAUSE_BREAK.search(sentence, condition.end())
        end = clause_end.start() if clause_end else len(sentence)
        span = sentence[condition.start() : end]
        if not (_WEIGHT_WORD.search(span) and _CONDITION_DIRECTION.search(span)):
            continue
        if sentence[: condition.start()].strip():
            return sentence[: condition.start()]
        return _without_weight_conditions(sentence[end:])
    return sentence


def _alternative_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Check every claim that a skill other than the selection would rank above it.

    Such a claim must be about an admitted skill that SubRep lists in
    certified_alternatives, must state a condition, and the condition must be one SubRep
    computed: the same objective, the same direction and, when a number is given, the
    same threshold weight. Claims that an alternative should be used are always wrong.
    """

    decision = request.subrep_decision
    if decision.abstain:
        selected = None
    else:
        selected = decision.selected_skill_id
    excluded = {exclusion.skill_id for exclusion in request.exclusions}
    listed = request.certified_alternatives()["skills"]
    objectives = [item.objective_id.lower() for item in request.objective_weights]
    ids = _skill_ids(request)
    findings: dict[tuple[str, str], Finding] = {}

    def add(code: str, skill_id: str, message: str) -> None:
        findings.setdefault((code, skill_id), _finding(code, message))

    for sentence in _SENTENCE_BREAK.split(text):
        mentions = _mentions(sentence, ids)
        for advantage in _ADVANTAGE.finditer(sentence):
            if _negated(sentence, advantage.start()):
                continue
            claim_end = advantage.end()
            by = _PASSIVE_BY.match(sentence, advantage.end())
            agent = next((m for m in mentions if by is not None and m[0] == by.end()), None)
            if agent is not None:
                subject = agent[1]
                claim_end = agent[0] + len(agent[1])
            else:
                before = [skill_id for start, skill_id in mentions if start < advantage.start()]
                subject = before[-1] if before else None
            if subject is None or subject == selected:
                continue
            if subject in excluded:
                add(
                    "ALTERNATIVE_NOT_ELIGIBLE",
                    subject,
                    f"explanation offers excluded skill {subject!r} as an alternative; only "
                    "admitted skills listed in certified_alternatives can be",
                )
                continue
            if subject not in listed:
                add(
                    "ALTERNATIVE_UNSUPPORTED",
                    subject,
                    f"explanation says {subject!r} would rank higher, but SubRep lists no "
                    "condition under which it would",
                )
                continue
            # "... would outscore X if ..." or "If ..., Y would outscore X".
            condition = _CONDITION_WORD.search(sentence, claim_end)
            condition_end = len(sentence)
            if condition is None:
                leading = list(_CONDITION_WORD.finditer(sentence, 0, advantage.start()))
                condition = leading[-1] if leading else None
                condition_end = advantage.start()
            if condition is None:
                add(
                    "ALTERNATIVE_UNCONDITIONAL",
                    subject,
                    f"explanation prefers {subject!r} without stating the condition under "
                    "which it would score higher",
                )
                continue
            problem = _condition_problem(
                sentence[condition.end() : condition_end], listed[subject]["conditions"], objectives
            )
            if problem:
                add("ALTERNATIVE_CONDITION_MISMATCH", subject, f"for {subject!r}: {problem}")
        for clause in _clauses(sentence):
            clause_mentions = _mentions(clause, ids)
            for pattern in _AS_DECISION_PATTERNS:
                for match in pattern.finditer(clause):
                    if _negated(clause, match.start()):
                        continue
                    near = [
                        skill_id
                        for start, skill_id in clause_mentions
                        if skill_id != selected and abs(start - match.start()) <= 60
                    ]
                    for skill_id in near:
                        add(
                            "ALTERNATIVE_AS_DECISION",
                            skill_id,
                            f"explanation says {skill_id!r} should be used instead; alternatives "
                            "are advisory and SubRep's selection stands",
                        )
    return list(findings.values())


def _condition_problem(
    condition_text: str, conditions: list[dict[str, Any]], objectives: list[str]
) -> str | None:
    """Why a stated condition is not one SubRep computed, or None when it matches.

    The condition is read as an objective, then a direction, then an optional number.
    A condition the wording does not expose this way is not checked.
    """

    names = "|".join(re.escape(name) for name in sorted(objectives, key=len, reverse=True))
    objective = re.search(rf"(?<![\w.])(?P<objective>{names})(?![\w-])", condition_text)
    if objective is None:
        return None
    direction = _CONDITION_DIRECTION.search(condition_text, objective.end())
    if direction is None:
        return None
    stated_direction = "ABOVE" if direction["above"] else "BELOW"
    numbers = list(_CONDITION_NUMBER.finditer(condition_text, direction.start()))
    candidates = [
        item
        for item in conditions
        if item["objective_id"].lower() == objective["objective"]
        and item["direction"] == stated_direction
    ]
    stated = f"{objective['objective']} weight {stated_direction.lower()}"
    if not candidates:
        computed = "; ".join(
            f"{item['objective_id']} weight {item['direction'].lower()} {item['threshold_weight']:.6g}"
            for item in conditions
        )
        return f"the stated condition ({stated}) is not one SubRep computed ({computed})"
    if not numbers:
        return None
    # "rises above 0.5 (from 0.45)" also names the current weight, so the condition
    # holds when any number given is the threshold.
    for number in numbers:
        scale = 100.0 if number["percent"] else 1.0
        value = float(number["number"]) / scale
        tolerance = _tolerance(number["number"]) / scale
        if any(abs(value - item["threshold_weight"]) <= tolerance for item in candidates):
            return None
    written = ", ".join(number.group(0).strip() for number in numbers)
    return (
        f"the stated threshold ({written}) for {stated} differs from SubRep's "
        f"{candidates[0]['threshold_weight']:.6g}"
    )


# --- Gates, epsilon and the CVaR tail level -------------------------------------------
# "PDS-CVaR" and "PDS-epsilon" name the CVaR and PDS gates.
_GATE = r"(?P<gate>pds[- ]?cvar|cvar|cds|pds(?:[- ]?(?:epsilon|ε))?)\b(?!\s*(?:/|,|or|and)\s*(?:cds|pds|cvar)\b)"
# Admission wording only: "PDS rejected it" is about the base gate of a CVAR skill.
_GATE_CLAIMS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\b(?:admitted|certified|accepted|approved)\s+(?:only\s+|solely\s+|instead\s+)?"
        rf"(?:by|through|via|under|with|at)\s+"
        rf"(?:the\s+|its\s+|a\s+)?(?:sub ?rep\s+)?{_GATE}",
        rf"\bpass(?:ed|es|ing)?\s+(?:the\s+|its\s+)?(?:sub ?rep\s+)?{_GATE}",
        rf"\b{_GATE}(?:\s+gate)?[- ](?:admitted|certified|certificate)\b",
        rf"\bgate[_ ]type\s*(?:is|=|:|of|was)?\s*{_GATE}",
    )
)
_VALUE_NUMBER = r"(?P<number>[-+]?(?:\d+(?:\.\d+)?|\.\d+))(?P<percent>\s*%)?"
_VALUE_LINK = r"\s*(?:\(\s*[^)]{1,12}\)\s*)?(?:value\s+)?(?:of|=|:|is|was|at|set\s+to)?\s*(?:about\s+)?"
_EPSILON_CLAIM = re.compile(rf"(?<![\w-])(?:max_certificate_epsilon|epsilon|ε)(?![\w-]){_VALUE_LINK}{_VALUE_NUMBER}")
# "alpha" also names the MDN's Dirichlet parameters (mdn_alpha), which are not a tail level.
_TAIL_CLAIM = re.compile(
    rf"(?<![\w-])(?<!mdn_)(?<!mdn )(?<!dirichlet )"
    rf"(?P<word>cvar[_ ]confidence|confidence\s+level|tail\s+(?:level|share|fraction|probability)|"
    rf"α|alpha)(?![\w-]){_VALUE_LINK}{_VALUE_NUMBER}"
    rf"|\b(?:lowest|worst|bottom)\s+(?P<share>\d+(?:\.\d+)?)\s*%"
)


# "all passed CDS except X": the claim is about the others, not about X.
_EXCEPTED = re.compile(r"\b(?:except(?:\s+for)?|but|other\s+than|apart\s+from|save\s+for)\s+(?:the\s+)?$")
_QUANTIFIED = re.compile(r"\b(?:all|every|each|both)\b")


def _gate_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """A skill described as admitted by, or certified by, a gate other than its own.

    A CVAR skill was admitted by CVaR, so "admitted by PDS" is wrong for it while its base
    gate is known to have rejected it (a negative base_margin). CVaR may also decide alone,
    so with no base margin, or a non-negative one, its base gate may have passed and a
    CDS or PDS claim about it is not checked. A claim about all skills ("all passed CDS
    except X") is about no single skill, and an excepted skill is never its subject.
    """

    gates = {skill.skill_id: skill.gate_type for skill in request.admitted_skills}
    base_rejected = {
        skill.skill_id
        for skill in request.admitted_skills
        if skill.cvar_evidence is not None
        and skill.cvar_evidence.base_margin is not None
        and skill.cvar_evidence.base_margin < 0.0
    }
    ids = _skill_ids(request)
    wrong: dict[str, set[str]] = {}
    for sentence in _SENTENCE_BREAK.split(text):
        clauses = _clauses(sentence)
        mentions = [_mentions(clause, ids) for clause in clauses]
        for index, clause in enumerate(clauses):
            own = [(at, skill_id) for at, skill_id in mentions[index] if not _EXCEPTED.search(clause[:at])]
            for pattern in _GATE_CLAIMS:
                for match in _asserted(pattern, clause):
                    named_before = any(at < match.start() for at, _ in own)
                    if not named_before and _QUANTIFIED.search(clause[: match.start()]):
                        continue
                    subject = _subject([*mentions[:index], own, *mentions[index + 1 :]], index, match.start())
                    if subject is None and len(gates) == 1:
                        subject = next(iter(gates))
                    claimed = _gate_name(match["gate"])
                    if subject not in gates or claimed == gates[subject]:
                        continue
                    if gates[subject] == "CVAR" and claimed != "CVAR" and subject not in base_rejected:
                        continue
                    wrong.setdefault(subject, set()).add(claimed)
    return [
        _finding(
            "GATE_MISMATCH",
            f"explanation says {skill_id!r} was admitted by {' and '.join(sorted(claimed))}, "
            f"but its gate_type is {gates[skill_id]}",
        )
        for skill_id, claimed in sorted(wrong.items())
    ]


_COUNT_WORDS = {
    word: number
    for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
# Plural counts only: "one skill" is as often the selected skill as a group. The group
# may be named before "skills" ("five admitted skills") or after it ("were excluded").
_SKILL_COUNT = re.compile(
    rf"(?<![\w.-])(?P<before>(?:top|first|best|leading|highest[- ]scoring)\s+)?"
    rf"(?P<count>{'|'.join(_COUNT_WORDS)}|\d+)\s+(?:(?P<other>other|remaining)\s+)?"
    r"(?:(?P<group>admitted|excluded|rejected|certified|candidate|eligible|ranked)\s+)?skills\b"
    r"(?:\s+(?:were|are|was|is|have\s+been|has\s+been|had\s+been|got|remained?)\s+(?:\w+ly\s+)?"
    r"(?P<state>admitted|excluded|rejected|eligible|ranked)\b)?"
)
# "Four skills were excluded (a, b, c and d)": the count of its own list.
_LISTED = re.compile(r"(?:\s+[a-z_-]+){0,4}?\s*\((?P<items>[^()]+)\)")
_LIST_SEPARATOR = re.compile(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+")
_ADMITTED_GROUP = frozenset({"admitted", "eligible", "ranked"})
_EXCLUDED_GROUP = frozenset({"excluded", "rejected"})


def _skill_count_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """A number of skills that counts no group of the request.

    A CVaR live answer wrote "Six skills" and then named eight. The count may be of the
    admitted skills, the excluded ones, all of them, or the exclusions at one stage or for
    one reason; "two other skills" leaves one out, and "the top two skills" may be any
    number up to the admitted count. A count that names its group ("five admitted
    skills", "two skills were excluded") must count that group: with two admitted and five
    excluded, "five admitted skills" is wrong although five counts the exclusions. A count
    followed by a bracketed list of that many items counts the list.
    """

    groups = Counter(exclusion.stage for exclusion in request.exclusions)
    groups.update(exclusion.reason_code for exclusion in request.exclusions)
    admitted, excluded = len(request.admitted_skills), len(request.exclusions)
    any_group = {admitted, excluded, admitted + excluded, *groups.values()}
    exclusion_groups = {excluded, *groups.values()}
    wrong: set[str] = set()
    for sentence in _SENTENCE_BREAK.split(text):
        listed = {
            (match.group(0).strip(), len([item for item in _LIST_SEPARATOR.split(found["items"]) if item.strip()]))
            for match in _SKILL_COUNT.finditer(sentence)
            if (found := _LISTED.match(sentence, match.end())) is not None
        }
        for clause in _clauses(sentence):
            for match in _SKILL_COUNT.finditer(clause):
                written = match["count"]
                number = int(written) if written.isdigit() else _COUNT_WORDS[written]
                named = {match["group"], match["state"]}
                if named & _ADMITTED_GROUP and not named & _EXCLUDED_GROUP:
                    counts = {admitted}
                elif named & _EXCLUDED_GROUP and not named & _ADMITTED_GROUP:
                    counts = exclusion_groups
                else:
                    counts = any_group
                allowed = counts | ({count - 1 for count in counts} if match["other"] else set())
                if match["before"] and number <= admitted:
                    continue
                if (match.group(0).strip(), number) in listed:
                    continue
                if number not in allowed and not _negated(clause, match.start()):
                    wrong.add(match.group(0).strip())
    if not wrong:
        return []
    return [
        _finding(
            "SKILL_COUNT_MISMATCH",
            f"explanation counts {', '.join(repr(item) for item in sorted(wrong))}, but the request "
            f"has {admitted} admitted and {excluded} excluded skills",
        )
    ]


_SELECTED_SKILL = re.compile(r"\b(?:selected|chosen|recommended|picked)\s+skill\b")


def _cvar_admission_omitted(request: RecommendationRequest, text: str) -> list[Finding]:
    """A selected skill admitted by CVaR must be said to be, since CVaR admitted it.

    Naming CVaR is not enough ("CVaR is a risk measure"): the explanation must say, with
    admission wording, that the selected skill was admitted by CVaR. A claim with no skill
    in its sentence is about "the selected skill" if it says so, else the skill named last.
    """

    decision = request.subrep_decision
    gates = {skill.skill_id: skill.gate_type for skill in request.admitted_skills}
    selected = decision.selected_skill_id
    if decision.abstain or gates.get(selected) != "CVAR":
        return []
    ids = _skill_ids(request)
    carried = selected if len(gates) == 1 else None
    for sentence in _SENTENCE_BREAK.split(text):
        clauses = _clauses(sentence)
        mentions = [_mentions(clause, ids) for clause in clauses]
        for index, clause in enumerate(clauses):
            for pattern in _GATE_CLAIMS:
                for match in _asserted(pattern, clause):
                    if _gate_name(match["gate"]) != "CVAR":
                        continue
                    subject = _subject(mentions, index, match.start())
                    if not mentions[index] and _SELECTED_SKILL.search(clause[: match.start()]):
                        subject = selected
                    if (subject or carried) == selected:
                        return []
        named = [skill_id for found in mentions for _, skill_id in found]
        if named:
            carried = named[-1]
    return [
        _finding(
            "CVAR_ADMISSION_NOT_STATED",
            f"explanation does not say that {decision.selected_skill_id!r} was admitted by CVaR",
        )
    ]


def _gate_name(written: str) -> str:
    if "cvar" in written:
        return "CVAR"
    return "CDS" if written.startswith("cds") else "PDS"


def _certificate_value_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """An epsilon or CVaR tail level that is none of the request's values of that kind.

    Both are often 0.1, so a number that is both is accepted for either; one that is only
    a tail level, given as epsilon, is not.
    """

    payload = request.to_dict()
    epsilons = list(_keyed_numbers(payload, lambda key: "epsilon" in key))
    # An excluded skill's epsilon is written only in its reason: "Certificate epsilon 0.05 exceeds".
    epsilons += [
        float(match["number"])
        for leaf in _text_leaves(payload)
        for match in _EPSILON_CLAIM.finditer(_normalise(leaf))
        if not match["percent"]
    ]
    # The LunarLander requests also name both in task_context: pds_epsilon, cvar_tail_level.
    tails = list(_keyed_numbers(payload, lambda key: key == "cvar_confidence" or "tail_level" in key))
    alphas = tails + list(_keyed_numbers(payload, lambda key: key == "mdn_alpha"))
    wrong: dict[str, set[str]] = {}
    for sentence in _SENTENCE_BREAK.split(text):
        for clause in _clauses(sentence):
            for match in _EPSILON_CLAIM.finditer(clause):
                if not _negated(clause, match.start()) and not _value_in(match, epsilons):
                    wrong.setdefault("EPSILON_MISMATCH", set()).add(match.group(0).strip())
            for match in _TAIL_CLAIM.finditer(clause):
                if _negated(clause, match.start()):
                    continue
                allowed = alphas if match["word"] in ("α", "alpha") else tails
                if not _value_in(match, allowed):
                    wrong.setdefault("TAIL_LEVEL_MISMATCH", set()).add(match.group(0).strip())
    names = {"EPSILON_MISMATCH": ("epsilon", epsilons), "TAIL_LEVEL_MISMATCH": ("CVaR tail level", tails)}
    return [
        _finding(
            code,
            f"explanation states {', '.join(repr(item) for item in sorted(claims))}, but the "
            f"request's {names[code][0]} values are {sorted(set(names[code][1])) or 'none'}",
        )
        for code, claims in sorted(wrong.items())
    ]


def _keyed_numbers(value: Any, wanted: Callable[[str], bool], key: str = "") -> Iterable[float]:
    """Numbers held under a key that ``wanted`` accepts, at any depth."""

    if isinstance(value, Mapping):
        for child_key, child in value.items():
            yield from _keyed_numbers(child, wanted, str(child_key))
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _keyed_numbers(child, wanted, key)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and wanted(key):
        yield float(value)


def _value_in(match: re.Match[str], values: list[float]) -> bool:
    groups = match.groupdict()
    written = groups["number"] or groups.get("share")
    if groups["percent"] or groups.get("share"):
        size = float(written) / 100.0
        return any(abs(size - value) <= _tolerance(written) / 100.0 for value in values)
    return any(_matches(written, value) for value in values)


# --- Certificate records, context labels and decision history ------------------------
_RECORD_FIELDS = {
    "seed": r"seed",
    "gamma": r"gamma|discount(?:\s+factor)?",
    "episode_length": r"episode[ _]length|episodes?\s+of\s+length",
}
_RECORD_PATTERNS = {
    name: re.compile(
        rf"\b(?:{words})\b\s*(?:of|=|:|is|was|set\s+to)?\s*(?P<number>\d+(?:\.\d+)?|\.\d+)"
    )
    for name, words in _RECORD_FIELDS.items()
}
# "certified" is left out: an assumption may fairly mention certification conditions.
_MEASURED_WORD = re.compile(r"\b(?:measured|observed|empirical\w*)\b")
_REQUIRED_WORD = re.compile(r"\b(?:required|requirements?|demanded|asked\s+for)\b")
_ASSUMED_WORD = re.compile(r"\b(?:assum\w*|presum\w*)\b")
_PAST_DECISION = re.compile(
    r"\b(?:previously|last\s+time|historically|in\s+the\s+past|"
    r"in\s+(?:earlier|previous|prior)\s+(?:requests|decisions|runs|tasks))\b"
)
_DECISION_VERB = re.compile(r"\b(?:selected|chose|chosen|picked|preferred|recommended)\b")


def _certificate_record_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """Check seeds, discounts and episode lengths stated for a skill's certification."""

    records = request.to_dict()["context"]["certificate_records"]
    if not records:
        return []
    ids = list(records)
    wrong: dict[tuple[str, str], set[str]] = {}
    for sentence in _SENTENCE_BREAK.split(text):
        clauses = _clauses(sentence)
        mentions = [_mentions(clause, ids) for clause in clauses]
        for index, clause in enumerate(clauses):
            for name, pattern in _RECORD_PATTERNS.items():
                for match in pattern.finditer(clause):
                    if _negated(clause, match.start()):
                        continue
                    subject = _subject(mentions, index, match.start())
                    owners = [subject] if subject is not None else ids
                    if not any(_matches(match["number"], records[skill][name]) for skill in owners):
                        for skill in owners:
                            wrong.setdefault((skill, name), set()).add(match["number"])
    return [
        _finding(
            "CERTIFICATE_RECORD_MISMATCH",
            f"explanation gives {skill!r} {name} {', '.join(sorted(numbers))}, but its "
            f"certificate records {records[skill][name]}",
        )
        for (skill, name), numbers in sorted(wrong.items())
    ]


def _context_label_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """A user requirement or an assumption must not be presented as anything else.

    A clause that also carries the item's own label names both groups ("the user
    requirement ... and the assumption that landing_conditions ... are a stated
    requirement and an assumption"), so the other group's label there is not a claim
    about the item. Calling it measured always is.
    """

    groups = {
        "user requirement": (request.user_requirements, _REQUIRED_WORD, _ASSUMED_WORD),
        "assumption": (request.assumptions, _ASSUMED_WORD, _REQUIRED_WORD),
    }
    findings: list[Finding] = []
    for label, (items, own_word, other_word) in groups.items():
        for item_id in items:
            forms = {item_id.lower(), item_id.lower().replace("_", " ")}
            pattern = "|".join(rf"(?<![\w-]){re.escape(form)}(?![\w-])" for form in forms)
            for sentence in _SENTENCE_BREAK.split(text):
                for clause in _clauses(sentence):
                    if not re.search(pattern, clause):
                        continue
                    wrong_words = [_MEASURED_WORD]
                    if not own_word.search(clause):
                        wrong_words.append(other_word)
                    for word in wrong_words:
                        match = word.search(clause)
                        if match and not _negated(clause, match.start()):
                            findings.append(
                                _finding(
                                    "CONTEXT_LABEL_MISMATCH",
                                    f"explanation calls the {label} {item_id!r} "
                                    f"{match.group(0)}, but SubRep supplied it as a {label}",
                                )
                            )
                            break
    return findings


# How an explanation names each context group; "requirement-style data" is not a mention.
_CONTEXT_GROUP_MENTIONS = {
    "user_requirements": re.compile(
        r"(?<![\w.])(?:context\.)?user[_ ]requirements?\b|\bstated requirements?\b"
    ),
    "assumptions": re.compile(r"(?<![\w.])(?:context\.)?assumptions?\b"),
}
# Words after a mention that say the group is empty ("are empty", "were not supplied"),
# or that it was not used, which says nothing about what it holds.
_EMPTY_WORDING = re.compile(
    r"\b(?:empty|none|nil|null|absent|blank|missing)\b|\{\s*\}"
    r"|\b(?:is|are|was|were)\s+(?:not|never)\s+(?:supplied|provided|given|stated|set|"
    r"included|listed|present|used|presented|treated|counted|relied)\b"
)
# A mention after "any" or "if" is hypothetical: "any assumption would be taken as true".
_HYPOTHETICAL = re.compile(r"\b(?:any|if)\b")
# Where the words around a mention stop counting for it. Commas do not, so a list
# "certificate_records, user_requirements, and assumptions are empty" reaches "empty",
# and "no certificate record, stated user requirement, or assumption" keeps its "no".
_SEGMENT_BOUNDARY = re.compile(
    r"[;:()]|\b(?:so|because|since|but|while|whereas|therefore|thus|hence)\b"
)


def _empty_context_claims(request: RecommendationRequest, text: str) -> list[Finding]:
    """An empty context group must not be described as holding items.

    Live answers called empty groups "stated requirements and assumptions". A mention is
    accepted when the words before it deny it ("no user requirements", "neither ... nor")
    or make it hypothetical ("any assumption"), or the words after it call it empty
    ("are empty", "were not supplied") or unused. The clause splitter is not used, because
    it splits "requirements and assumptions are empty" at the "and".
    """

    findings: list[Finding] = []
    for group, mention in _CONTEXT_GROUP_MENTIONS.items():
        if getattr(request, group):
            continue
        for sentence in _SENTENCE_BREAK.split(text):
            described = next(
                (match for match in mention.finditer(sentence) if not _said_empty(sentence, match)),
                None,
            )
            if described is not None:
                findings.append(
                    _finding(
                        "EMPTY_CONTEXT_DESCRIBED",
                        f"explanation describes {described.group(0)!r}, but SubRep supplied "
                        f"no {group.replace('_', ' ')}",
                    )
                )
                break
    return findings


def _said_empty(sentence: str, match: re.Match[str]) -> bool:
    starts = [found.end() for found in _SEGMENT_BOUNDARY.finditer(sentence, 0, match.start())]
    before = sentence[starts[-1] if starts else 0 : match.start()]
    end = _SEGMENT_BOUNDARY.search(sentence, match.end())
    after = sentence[match.end() : end.start() if end else len(sentence)]
    return (
        _negated_earlier(before, len(before))
        or bool(_HYPOTHETICAL.search(before))
        or bool(_EMPTY_WORDING.search(after))
    )


_ORDER_MENTION = re.compile(
    r"objective[_ ]order|order of (?:the )?objectives|listed first|(?:is|are) listed before|"
    r"comes? first"
)
_PRIORITY_WORD = re.compile(
    r"\b(?:dominan\w*|priorit\w*|precedence|more important|most important|"
    r"matters? (?:more|most)|primary)\b"
)
# Words that make one the cause of the other: "lists safety first, so safety dominates".
_CAUSE_WORD = re.compile(
    r"\b(?:so|therefore|thus|hence|because|since|means?|meaning|making|makes?|gives?|"
    r"sets?|determines?|decides?|implies)\b"
)
_PRIORITY_FROM_WEIGHTS = re.compile(
    r"\b(?:from|by)\s+(?:the\s+)?(?:objective[_ ])?weights\b|\bweights?\s+alone\b"
)


def _objective_order_claims(text: str) -> list[Finding]:
    """objective_order only lists the objectives; priority comes from the weights.

    A live answer wrote "objective_order lists safety before efficiency, so safety carries
    the dominant weight". A sentence is flagged when an order and a priority word are
    joined by a cause word, unless the priority is denied or traced to the weights.
    """

    for sentence in _SENTENCE_BREAK.split(text):
        order = _ORDER_MENTION.search(sentence)
        priority = _PRIORITY_WORD.search(sentence)
        if order is None or priority is None or _PRIORITY_FROM_WEIGHTS.search(sentence):
            continue
        if _negated(sentence, priority.start()) or _negated(sentence, order.start()):
            continue
        first, second = sorted((order, priority), key=lambda match: match.start())
        if _CAUSE_WORD.search(sentence, first.end(), second.start()):
            return [
                _finding(
                    "OBJECTIVE_ORDER_AS_PRIORITY",
                    "explanation gives the objective order as the priority, but priority "
                    "comes from objective_weights alone",
                )
            ]
    return []


def _past_decision_claims(text: str) -> list[Finding]:
    """The request holds no earlier decisions, so any described is invented."""

    for sentence in _SENTENCE_BREAK.split(text):
        for clause in _clauses(sentence):
            past = _PAST_DECISION.search(clause)
            if past and _DECISION_VERB.search(clause) and not _negated(clause, past.start()):
                return [
                    _finding(
                        "PAST_DECISION_CLAIM",
                        "explanation describes an earlier decision, but the request holds none",
                    )
                ]
    return []
