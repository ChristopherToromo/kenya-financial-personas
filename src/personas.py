"""Step 7 - Name the segments and attach a playbook to each.

Segment numbers from EM are arbitrary, so names are given by rules on each segment's
behaviour profile (theta), not by position.
"""
from __future__ import annotations

import numpy as np

from src.data import FEATURES

PLAYBOOK = {
    "Salaried planner": {
        "who": "Formally employed, urban and educated. Already banked, insured and saving for retirement.",
        "needs": "Growing wealth: pension top-ups, investments, insurance cover, home and education loans.",
        "offer": "Voluntary pension and money market funds, bundled cover, salary-linked credit.",
        "channel": "Banking app and payroll partnerships; relationship managers for the top end.",
        "watch": "Easy to lose to a rival with a better rate: protect with loyalty pricing.",
    },
    "Debt-free digital saver": {
        "who": "Young, urban, smartphone users who avoid debt and keep money aside.",
        "needs": "Somewhere better than mobile money to grow savings, and simple protection.",
        "offer": "Goal-based savings with interest, a first money market fund, micro-insurance.",
        "channel": "In-app journeys and push nudges; no branch visit needed.",
        "watch": "Low credit appetite: lead with saving, not loans.",
    },
    "Stretched digital borrower": {
        "who": "Young, urban, digital and heavy users of Fuliza and the Hustler Fund; most have defaulted.",
        "needs": "Getting debt under control without losing access to credit.",
        "offer": "Debt consolidation, credit tied to a savings habit, repayment reminders, money coaching.",
        "channel": "App and USSD, with plain-language repayment plans.",
        "watch": "High default risk: limits should grow only with on-time repayment.",
    },
    "Community borrower": {
        "who": "Older, rural and lower-income; few smartphones. Lives on chama savings and shop or moneylender credit.",
        "needs": "Cheaper, safer credit and a safe place for group savings.",
        "offer": "Digital chama wallets, group loans, crop or stock-based credit, agent banking.",
        "channel": "Agents, USSD and chama meetings, in Kiswahili and local languages.",
        "watch": "Most worried about daily needs: price for affordability and avoid harsh recovery.",
    },
    "Offline and left out": {
        "who": "Older, rural and poorest; mostly women. Few smartphones, a third without mobile money, almost no other financial service.",
        "needs": "First steps: a phone, an ID, mobile money and a tiny savings habit.",
        "offer": "Free basic mobile wallet, micro-savings, links to social protection payments.",
        "channel": "Agents and community groups; feature-phone USSD.",
        "watch": "A social-impact segment: low revenue now, high lifetime potential.",
    },
}
NAMES = list(PLAYBOOK)


def name_segments(theta: np.ndarray) -> list[str]:
    """Map each segment (row of theta, P(behaviour = yes)) to a persona name."""
    f = {name: i for i, name in enumerate(FEATURES)}
    t = np.asarray(theta)
    left = list(range(len(t)))
    names = {}

    def take(score, name):
        i = max(left, key=score)
        names[i] = name
        left.remove(i)

    take(lambda i: t[i, f["NSSF"]] + t[i, f["Saves for old age"]], "Salaried planner")
    take(lambda i: -t[i, f["Mobile money"]] - t[i, f["Informal loan (shop, friends, moneylender)"]], "Offline and left out")
    take(lambda i: t[i, f["Smartphone"]] + t[i, f["Has defaulted on a loan"]] + t[i, f["Hustler Fund"]], "Stretched digital borrower")
    take(lambda i: t[i, f["Smartphone"]] - t[i, f["Has defaulted on a loan"]], "Debt-free digital saver")
    for i in left:
        names[i] = "Community borrower"
    return [names[i] for i in range(len(t))]
