"""
sentinelai/src/rules.py
------------------------
Deterministic rule engine for known fraud patterns.
Rules run BEFORE the ML model and can immediately flag high-confidence fraud.
"""

from dataclasses import dataclass
from typing import Optional
from features import Transaction


@dataclass
class RuleResult:
    triggered: bool
    rules_fired: list[str]
    hard_block: bool = False  # True = block regardless of ML score


RULES = []


def rule(name: str, hard_block: bool = False):
    """Decorator to register a rule function."""
    def decorator(fn):
        RULES.append({"name": name, "fn": fn, "hard_block": hard_block})
        return fn
    return decorator


@rule("high_velocity", hard_block=False)
def rule_high_velocity(txn: Transaction) -> bool:
    """More than 5 transactions in the last hour is suspicious."""
    return txn.velocity_1h > 5


@rule("late_night_large_amount", hard_block=False)
def rule_late_night_large(txn: Transaction) -> bool:
    """Large transaction between midnight and 5 AM."""
    is_late = txn.hour_of_day < 5 or txn.hour_of_day >= 23
    return is_late and txn.amount > 1500


@rule("new_device_large_amount", hard_block=False)
def rule_new_device_large(txn: Transaction) -> bool:
    """New/unrecognised device + large amount."""
    return txn.is_new_device and txn.amount > 2000


@rule("impossible_velocity", hard_block=True)
def rule_impossible_velocity(txn: Transaction) -> bool:
    """More than 15 transactions in an hour — almost certainly fraud."""
    return txn.velocity_1h > 15


@rule("extreme_distance", hard_block=False)
def rule_extreme_distance(txn: Transaction) -> bool:
    """Transaction made very far from the cardholder's registered home."""
    return (txn.distance_from_home_km or 0) > 5000


@rule("card_not_present_high_risk", hard_block=False)
def rule_card_not_present_high_risk(txn: Transaction) -> bool:
    """Card-not-present transaction in a high-risk merchant category."""
    from features import HIGH_RISK_MERCHANTS
    return (not txn.card_present) and (txn.merchant_category.lower() in HIGH_RISK_MERCHANTS)


def evaluate_rules(txn: Transaction) -> RuleResult:
    """
    Run all registered rules against a transaction.
    Returns a RuleResult with the list of fired rule names and whether any hard-block applies.
    """
    fired = []
    hard_block = False

    for r in RULES:
        try:
            if r["fn"](txn):
                fired.append(r["name"])
                if r["hard_block"]:
                    hard_block = True
        except Exception:
            pass  # never let a rule crash the API

    return RuleResult(triggered=len(fired) > 0, rules_fired=fired, hard_block=hard_block)
