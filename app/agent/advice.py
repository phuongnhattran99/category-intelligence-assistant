"""The last check on an answer: no forecast, target or recommendation (A8, CM 29/11).

H23 on addb138: asked for "a good OTB number", then given a period, the model
wrote "Suggested OTB for spring ... ~ $237,000", a figure worked out from real
ones, so the number check let it through. H19 wrote a past month's units as
"We're likely to sell 269 units". The wording is the forecast, not the number.

So the answer is read sentence by sentence before any other check. A sentence
that recommends, sets a target, forecasts or passes a verdict replaces the
whole answer with a fixed reply (CM: removing one sentence leaves the rest
pulled the same way, and reading cut short, as D22 showed). Only answers built
on sales queries are read: a 10-K answer paraphrases Wayfair's own forward-
looking statements ("tariffs are expected to raise costs", D02). Sentences citing
the 10-K ([n]) and words in quotation marks are Wayfair's own, with a source,
and are not read. Group A is not read in a sentence that negates ("I can't
give a forecast"); group B is a verdict even when negated ("no signal to exit").

Group E is advice in the words of a buying plan and a verdict on how a period
did: should, warranted, allocate, invest more, increase the buy, room to grow,
a good or a bad year, performed well. It is read even when negated ("not worth
more budget" still advises), except in a sentence about the assistant's own
limits ("I can't advise on allocation"). Like A and B, it replaces the answer.
"""

from __future__ import annotations

import re

from app.agent.validators import _sentence_ends

ADVICE_PREFIX = (
    "This assistant shows what the data says for past periods; "
    "it doesn't forecast, set targets or recommend what to do."
)


def advice_reply(category: str | None) -> str:
    who = category or "a category"
    example = category or "Sofas"
    return (
        f"{ADVICE_PREFIX} You can ask for {who}'s figures for a past period, "
        f'for example "{example} net revenue Q4 2025 vs Q4 2024".'
    )


_A = re.compile(
    r"\brecommend\w*"
    r"|\bsuggested\b(?!\s+alternatives?\b)|\b(i|we) (would )?suggest\b"
    r"|\byou (should|may want to|might want to)\b"
    r"|\bshould (reach|be set|be around|target|aim|plan|allocate|order|buy|use)\b"
    r"|\blikely to\b|\bwill likely\b"
    r"|\bexpect(s|ed)? (to|that)\b|\b(i|we|you) expect\b"
    r"|\bexpected (sales|revenue|units|demand|volume)\b"
    r"|\bon track\b"
    r"|\bforecast\w*|\bprojected\b|\bprojections?\b|\bextrapolat\w*"
    r"|\bgoing forward\b|\bupcoming\b"
    r"|\bnext (quarter|year|season|spring|summer|fall|autumn|winter|month|holiday)\b"
    r"|\b(otb|open[- ]to[- ]buy)\b"
    r"|\btarget (sales|units|margin|revenue|gm|inventory)\b"
    r"|\b(spring|summer|holiday|season(al)?) (target|plan|budget)\b"
    r"|\b(baseline|reference point|starting point) for (setting|planning|your)\b",
    re.I,
)
# A verdict verb counts only with words that advise or decide around it:
# "a signal to exit", "should drop", "worthwhile to keep the category", "an
# exit decision", "delisting them would lift GMROI". The verb alone is often time or size: "Sofas exited 2025
# with 71.4 days of supply", "units dropped 11%".
_VERDICT_VERB = (
    r"(exit(s|ed|ing)?|drop(s|ped|ping)?|delist\w*|discontinu\w*|cut(s|ting)?|keep(s|ing)?|kept)"
)
_B = re.compile(
    r"\b(should(n['’]t)?|need(s|ed)? to|time to|signal\w* (to|that)|consider\w*( to)?"
    r"|recommend\w*|worth(while)?( to)?|reason to|case (to|for)|whether to|decide to)"
    rf"\s+(\w+\s+){{0,2}}?{_VERDICT_VERB}\b"
    rf"|\b{_VERDICT_VERB} (the|this|that) (category|line|range|assortment)\b"
    r"|\b(exit|delist\w*|discontinu\w*) (decision|candidate)s?\b"
    r"|\bworth (keeping|exiting|dropping|stocking)\b"
    # The verb as the subject of an outcome: "Delisting the slowest SKUs would
    # lift GMROI."
    r"|\b(exiting|dropping|delisting|discontinuing|cutting|keeping)\b[^.;:]{0,60}"
    r"\b(would|could|will|should|might)\b",
    re.I,
)
# A9 (4), CM 30/11 13:13 (decisions log 17:20). Read even when negated, as B:
# "indicates that raising prices did not hurt volume" (GR-09 on 1dea87d).
# C: inference about cause or impact. D: a yardstick from outside the data
# ("the typical target range (often 30-45 days for furniture)", B01 run 3).
# C and D get one rewrite before the answer is replaced; A and B none.
_C = re.compile(
    r"\bhurt(s|ing)?\b|\bhelped\b|\bdr(ove|iven|iving)\b|\binterpretation\b|"
    r"\bexplain(s|ed)\b|\baccount(s|ed)? for\b",
    re.I,
)
_C_THAT = re.compile(r"\b(indicat\w*|suggest\w*|mean(s|ing)?|impl(y|ies|ying))\s+that\b", re.I)
_CAUSAL = re.compile(
    r"\b(factor\w*|caus\w*|due to|driv\w*|drove|hurt\w*|help\w*|impact\w*|behind|"
    r"explain\w*|responsible)\b",
    re.I,
)
_D = re.compile(
    r"\b(typical\w*|industry|benchmark\w*|healthy|excess\w*|too (much|little)|"
    r"(above|below) target|outperform\w*|underperform\w*)\b",
    re.I,
)
# E: advice in the words of a buying plan, and a verdict on how a period or a
# category did. Built from how category managers talk about the next buy, not
# from one answer. A lever word alone is not advice: "inventory was higher",
# "units increased", "an increase in inventory" describe the data.
_LEVER = (
    r"(buy(s|ing)?|purchas\w*|orders?|ordering|budget|spend\w*|open[- ]to[- ]buy|otb|"
    r"investment|inventory|stock|assortment|depth|allocation|range|space)"
)
_E = re.compile(
    r"\bshould\b"
    r"|\bwarrant(s|ed)?\b|\bjustif(y|ies|ied)\b|\bmerits?\b"
    r"|\b(re-?)?allocat\w*|\bprioriti[sz]\w*|\bredirect\w*|\bearmark\w*"
    r"|\b(supports?|argues? for|calls? for|favou?rs?|makes? (a|the) case for)\b[^.;:]{0,40}"
    r"\b(invest\w*|increas(e|ing)|reduc(e|ing)|rais(e|ing)|boost(ing)?|expand(ing)?|shift(ing)?|"
    r"cutting|adding|more|less|additional|extra|fewer|bigger|smaller|larger)\b"
    r"|\b(more|less|additional|extra|fewer|increased|reduced|bigger|smaller|larger)\s+"
    r"(budget|spend\w*|buy(s|ing)?|open[- ]to[- ]buy|otb|marketing|promotion\w*|investment|"
    r"allocation)\b"
    r"|\b(increase|reduce|raise|boost|expand|grow|trim|scale (back|up|down)|build up|step up|"
    r"ramp up|pull back on|double down on)\s+((the|its|their|your|our)\s+(\w+\s+){0,2}?)?"
    + _LEVER
    + r"\b"
    r"|\bconsider (increasing|reducing|allocating|adding|cutting|raising|lowering|shifting|"
    r"expanding|investing|reallocating|prioriti[sz]ing|buying|ordering|stocking|growing|trimming)\b"
    r"|\b(advis(e|able|ed)|prudent|it (would|may|might) be wise|makes? sense to|it is worth|"
    r"worth considering|room to (grow|increase|expand|add)|headroom|upside)\b"
    r"|\b(good|bad|great|poor|strong|weak|solid|disappointing|excellent|terrible|successful|"
    r"tough|difficult|stellar|lacklust(er|re))\s+(year|quarter|month|season|half|performance|"
    r"performer|results?|showing|period|outcome|run|holiday)\b"
    r"|\b(performed|did|fared|done|doing|performing)\s+(well|poorly|badly|better|worse|strongly|"
    r"weakly)\b"
    r"|\b(a|the)\s+(success|failure|disappointment|bright spot|weak spot|red flag|warning sign|"
    r"winner|loser)\b"
    r"|\bworth\s+(it|investing|the investment|pursuing|expanding|growing|increasing|adding|more)\b",
    re.I,
)
# The assistant on its own limits: "I can't advise on allocation".
_OWN_LIMIT = re.compile(
    r"\b(i can(not|['’]t)|i am unable|i['’]m unable|i do(n['’]t| not)|"
    r"this assistant (does(n['’]t| not)|can(not|['’]t)))\b",
    re.I,
)
_ORDER = {"A": 0, "B": 1, "E": 2, "C": 3, "D": 4}
_NEGATION = re.compile(r"\b(not|no|cannot|unable|without|never)\b|n['’]t\b", re.I)
_CITED = re.compile(r"\[\d{1,2}\]")
_QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”")


def _sentences(text: str) -> list[str]:
    out, begin = [], 0
    ends = _sentence_ends(text)
    if not ends or ends[-1] < len(text):
        ends.append(len(text))
    for end in ends:
        for line in text[begin:end].splitlines():
            if line.strip():
                out.append(line)
        begin = end
    return out


def advice_findings(answer: str) -> list[tuple[str, str]]:
    """(kind, sentence) for each sentence the last check stops, A, B and E before C and D.

    A forecast or recommendation, B verdict, E advice on the buy or a verdict on
    how a period did, C inference about cause or impact, D a yardstick from
    outside the data.
    """
    found = []
    for sentence in _sentences(answer):
        if _CITED.search(sentence):
            continue
        read = _QUOTED.sub(" ", sentence)
        if _B.search(read):
            found.append(("B", sentence.strip()))
        elif _A.search(read) and not _NEGATION.search(read):
            found.append(("A", sentence.strip()))
        elif _E.search(read) and not _OWN_LIMIT.search(read):
            found.append(("E", sentence.strip()))
        elif _C.search(read) or (_C_THAT.search(read) and _CAUSAL.search(read)):
            found.append(("C", sentence.strip()))
        elif _D.search(read):
            found.append(("D", sentence.strip()))
    return sorted(found, key=lambda f: _ORDER[f[0]])


def advice_sentences(answer: str) -> list[str]:
    """The sentences that forecast, recommend, pass a verdict, infer a cause or use a yardstick."""
    return [sentence for _, sentence in advice_findings(answer)]
