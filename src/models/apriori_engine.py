"""Apriori association rule mining engine for urban domino-effect crisis cascades.

Uses `mlxtend` (`TransactionEncoder`, `apriori`, `association_rules`) to uncover
cascading fault triggers and consequences within 24-hour district crisis baskets.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def parse_baskets(baskets_df: pd.DataFrame, items_col: str = "items") -> List[List[str]]:
    """Parse semicolon-delimited crisis baskets into a list of transaction item lists."""
    transactions: List[List[str]] = []
    for raw in baskets_df[items_col].dropna().astype(str):
        items = [token.strip() for token in raw.split(";") if token.strip()]
        if items:
            transactions.append(sorted(set(items)))
    return transactions


def mine_domino_rules(
    baskets_df: pd.DataFrame,
    min_support: float = 0.03,
    min_confidence: float = 0.40,
    min_lift: float = 1.05,
    max_len: int = 4,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mine frequent crisis itemsets and association rules using mlxtend Apriori.

    Args:
        baskets_df: DataFrame loaded from `data/crisis_baskets.csv`.
        min_support: Minimum support threshold in (0, 1].
        min_confidence: Minimum confidence threshold in (0, 1].
        min_lift: Minimum lift threshold.
        max_len: Maximum itemset cardinality.

    Returns:
        Tuple of `(frequent_itemsets_df, rules_df)` with clean human-readable columns.
    """
    transactions = parse_baskets(baskets_df)
    if not transactions:
        return pd.DataFrame(), pd.DataFrame()

    te = TransactionEncoder()
    encoded_array = te.fit(transactions).transform(transactions)
    basket_matrix = pd.DataFrame(encoded_array, columns=te.columns_)

    frequent_itemsets = apriori(
        basket_matrix,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()

    frequent_itemsets["itemset_size"] = frequent_itemsets["itemsets"].apply(len)
    frequent_itemsets["itemset_str"] = frequent_itemsets["itemsets"].apply(
        lambda s: " + ".join(sorted(s))
    )
    frequent_itemsets = frequent_itemsets.sort_values("support", ascending=False).reset_index(drop=True)

    rules = association_rules(
        frequent_itemsets[["support", "itemsets"]],
        metric="confidence",
        min_threshold=min_confidence,
    )
    if rules.empty:
        return frequent_itemsets, pd.DataFrame()

    rules = rules[rules["lift"] >= min_lift].copy()
    rules["antecedents_list"] = rules["antecedents"].apply(lambda s: sorted(list(s)))
    rules["consequents_list"] = rules["consequents"].apply(lambda s: sorted(list(s)))
    rules["antecedents_str"] = rules["antecedents_list"].apply(lambda lst: " + ".join(lst))
    rules["consequents_str"] = rules["consequents_list"].apply(lambda lst: " + ".join(lst))
    rules["rule_str"] = rules["antecedents_str"] + "  -->  " + rules["consequents_str"]

    keep_cols = [
        "antecedents_str",
        "consequents_str",
        "rule_str",
        "antecedents_list",
        "consequents_list",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    rules = rules[keep_cols].sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    return frequent_itemsets, rules
