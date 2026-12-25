"""Cross-check the additional output tables. Does not modify the survey CSVs."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product

from supplement import read, contrast


def results(name):
    return read(name, "results")


def check_exposures():
    source = {(int(z["block"]), {1:"D",2:"random"}[int(z["C"])]): int(z["connect"])
              for z in read("budget") if z["M"] == "2" and z["C"] in ("1","2")}
    runs = results("replay_reference")
    assert len(runs) == len(source) == 512
    assert {(int(z["block"]), z["rule"]):int(z["connect"]) for z in runs} == source
    assert all(float(z["max_error"]) <= 1e-8 for z in runs)
    rows = results("exposure_blocks")
    keys = [(c,a,g) for c,a in [("D","fixed"), ("random","fixed"), ("D","updated")]
            for g in ("top10","other40")]
    tally = {(int(z["block"]),z["rule"],z["analysis"],z["group"]):
             (int(z["selected"]),int(z["eligible"])) for z in rows}
    assert len(rows) == len(tally) == 256*len(keys)
    lower = 0
    for block in range(256):
        n = 300 - (source[block,"D"]+1)//2
        for c,a in (("D","fixed"),("random","fixed"),("D","updated")):
            pair = [tally[block,c,a,g] for g in ("top10","other40")]
            assert all(0 <= selected <= available for selected,available in pair)
            assert tuple(map(sum,zip(*pair))) == (4*n,5*n)
        d = tally[block,"D","fixed","top10"]
        rnd = tally[block,"random","fixed","top10"]
        assert d[1] == rnd[1]
        lower += d[0] < rnd[0]
    summary = results("exposure_summary")
    assert len(summary) == len(keys)
    for z in summary:
        key = z["rule"],z["analysis"],z["group"]
        selected,available = map(sum,zip(*(tally[(i,)+key] for i in range(256))))
        assert selected == int(z["selected"]) and available == int(z["eligible"])
        assert float(z["rate"]) == selected/available
        if key == ("D","fixed","top10"):
            assert lower == int(z["blocks_D_lower"])
    print("D and random exposure denominators match for 256 blocks. D lower in",lower)


def check_families():
    for name, count in {"surface_tests":5,"factor_family15":15,"budget_family":6,
                        "equal_family":6,"verify_family":4,"switch_family":9,
                        "original_top10":3,"budget_interactions":2,"verify_batch":2}.items():
        rows = sorted(results(name),key=lambda row: Q(row["p_fraction"]))
        assert len({z["term"] for z in rows}) == len(rows) == count
        for i,z in enumerate(rows):
            target = min(Q(1),max((count-j)*Q(x["p_fraction"]) for j,x in enumerate(rows[:i+1])))
            assert target == Q(z["holm_fraction"])
            assert 0 <= Q(z["p_fraction"]) <= target <= 1
    # Compare the packed-polynomial test against direct enumeration on a small example.
    d = [Q(1,3),Q(-1,4),Q(2,3),Q(0),Q(1,3)]
    extreme = sum(abs(sum(x*s for x,s in zip(d,sg))) >= abs(sum(d))
                  for sg in product((-1,1),repeat=len(d)))
    assert Q(contrast("check",d)["p_fraction"]) == Q(extreme,2**len(d))
    print("Nine supplementary Holm families and an exact sign-flip reference test passed.")


def check_samples():
    audit = results("audit")
    assert len(audit) == 8
    assert sum(int(z["planned"]) for z in audit) == sum(int(z["executed"]) for z in audit) == 29440
    common = Counter(int(z["block"]) for z in read("switch") if z["status"] == "ok")
    shared = sum(count == 12 for count in common.values())
    matched = results("switch_matched")
    assert len(matched) == 24
    assert all(int(z["n"]) == shared for z in matched if z["scope"]=="all_gamma")
    print("Eight survey files and",shared,"shared blocks across all 12 switch settings.")


if __name__ == "__main__":
    check_families()
    check_samples()
    check_exposures()
