from licenses import Asset, Verdict, audit, classify, to_markdown


def test_permissive_is_clear():
    for lid in ["MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0"]:
        assert classify(lid) is Verdict.CLEAR


def test_copyleft_needs_review():
    for lid in ["GPL-3.0", "AGPL-3.0", "MPL-2.0"]:
        assert classify(lid) is Verdict.REVIEW


def test_noncommercial_is_blocked():
    assert classify("CC-BY-NC-4.0") is Verdict.BLOCKED


def test_missing_licence_is_blocked():
    for lid in ["", None, "unknown", "NOASSERTION"]:
        assert classify(lid) is Verdict.BLOCKED


def test_unrecognised_licence_is_not_assumed_safe():
    assert classify("Some Company EULA v3") is Verdict.REVIEW


def test_one_blocker_blocks_the_whole_set():
    assets = [
        Asset("uci-bike", "dataset", "CC BY 4.0", "UCI"),
        Asset("vendor-model", "model", "", "internal"),
    ]
    assert audit(assets).overall is Verdict.BLOCKED


def test_review_before_clear_ordering():
    assets = [
        Asset("a", "dataset", "MIT", "x"),
        Asset("b", "code", "MPL-2.0", "y"),
    ]
    assert audit(assets).overall is Verdict.REVIEW


def test_all_permissive_is_clear():
    assets = [Asset("a", "dataset", "MIT", "x"), Asset("b", "code", "Apache-2.0", "y")]
    assert audit(assets).overall is Verdict.CLEAR


def test_summary_counts_match():
    assets = [
        Asset("a", "dataset", "MIT", "x"),
        Asset("b", "code", "GPL-3.0", "y"),
        Asset("c", "model", "", "z"),
    ]
    s = audit(assets).summary
    assert "3 assets" in s and "1 clear" in s and "1 need review" in s and "1 blocked" in s


def test_markdown_lists_every_asset():
    assets = [Asset("uci-bike", "dataset", "CC BY 4.0", "UCI")]
    md = to_markdown(assets, audit(assets))
    assert "uci-bike" in md and "| Asset |" in md
