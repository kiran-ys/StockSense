"""Phase 4 checks: Apriori correctness on a textbook example, algorithm agreement,
closed/maximal definitions, partition algorithm, no label leakage in rules."""

import pandas as pd
import pytest
from mlxtend.preprocessing import TransactionEncoder

from src.mining.apriori_miner import apriori_from_scratch, apriori_mlxtend
from src.mining.fpgrowth_miner import fpgrowth_mlxtend
from src.mining.itemset_compact import closed_and_maximal, partition_algorithm
from src.utils.db import read_sql

pytestmark = pytest.mark.integration  # needs downloaded data + pipeline outputs

# Classic market-basket example (Tan, Steinbach & Kumar)
BASKETS = [
    ["Bread", "Milk"],
    ["Bread", "Diapers", "Beer", "Eggs"],
    ["Milk", "Diapers", "Beer", "Cola"],
    ["Bread", "Milk", "Diapers", "Beer"],
    ["Bread", "Milk", "Diapers", "Cola"],
]


def items():
    te = TransactionEncoder()
    return pd.DataFrame(te.fit(BASKETS).transform(BASKETS), columns=te.columns_)


def as_set(df):
    return {(frozenset(i), round(s, 6)) for i, s in zip(df.itemsets, df.support)}


def test_scratch_apriori_matches_library_and_fpgrowth():
    a = apriori_from_scratch(items(), 0.6, max_len=3)
    b = apriori_mlxtend(items(), 0.6, 3)
    c = fpgrowth_mlxtend(items(), 0.6, 3)
    assert as_set(a) == as_set(b) == as_set(c)
    sup = dict(zip(a.itemsets, a.support))
    assert sup[frozenset({"Diapers", "Beer"})] == 0.6  # textbook value


def test_closed_maximal_hierarchy():
    freq = fpgrowth_mlxtend(items(), 0.4, 4)
    closed, maximal = closed_and_maximal(freq)
    assert set(maximal.itemsets) <= set(closed.itemsets) <= set(freq.itemsets)
    assert frozenset({"Milk", "Diapers", "Bread"}) in set(maximal.itemsets)


def test_partition_equals_fpgrowth():
    df = pd.concat([items()] * 4, ignore_index=True)
    part, _ = partition_algorithm(df, 0.4, 3, partitions=3)
    assert as_set(part) == as_set(fpgrowth_mlxtend(df, 0.4, 3))


def test_stored_rules_have_no_label_in_antecedent():
    r = read_sql("SELECT antecedent, consequent, status FROM rules")
    assert len(r) > 0
    assert not r.antecedent.str.contains("NEXT=").any()
    assert r.consequent.str.startswith("NEXT=").all()
    assert (r.status == "validated").any()
