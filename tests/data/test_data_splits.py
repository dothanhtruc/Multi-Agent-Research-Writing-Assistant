from data.splits import SPLITS, ratio_sizes, split_by_group

ITEMS = [f"item-{i:03d}" for i in range(200)]


def _group(item: str) -> str:
    return str(int(item[-3:]) // 4)  # 50 nhóm, mỗi nhóm 4 phần tử


def test_ratio_sizes():
    assert ratio_sizes(1000) == (100, 100)
    assert ratio_sizes(2321, 0.1, 0.1) == (232, 232)


def test_split_reproducible_same_seed():
    a = split_by_group(ITEMS, _group, n_val=20, n_test=20, seed=42)
    b = split_by_group(ITEMS, _group, n_val=20, n_test=20, seed=42)
    assert a == b


def test_split_differs_with_other_seed():
    a = split_by_group(ITEMS, _group, n_val=20, n_test=20, seed=42)
    b = split_by_group(ITEMS, _group, n_val=20, n_test=20, seed=7)
    assert a["test"] != b["test"]


def test_split_disjoint_and_complete():
    s = split_by_group(ITEMS, _group, n_val=20, n_test=20, seed=42)
    sets = [set(s[k]) for k in SPLITS]
    assert sum(len(x) for x in sets) == len(ITEMS)
    assert set().union(*sets) == set(ITEMS)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_groups_not_split_across():
    s = split_by_group(ITEMS, _group, n_val=20, n_test=20, seed=42)
    owner = {}
    for split, items in s.items():
        for it in items:
            assert owner.setdefault(_group(it), split) == split


def test_sizes_reach_target_and_keep_order():
    s = split_by_group(ITEMS, _group, n_val=21, n_test=21, seed=42)
    # nhóm 4 phần tử → vượt mục tiêu tối đa 3
    assert 21 <= len(s["test"]) <= 24 and 21 <= len(s["val"]) <= 24
    for items in s.values():
        assert items == sorted(items, key=ITEMS.index)


def test_row_level_split_independent_of_input_order():
    # khoá nhóm sắp xếp trước khi xáo → thứ tự đầu vào không ảnh hưởng việc gán split
    a = split_by_group(ITEMS, lambda x: x, n_val=10, n_test=10, seed=1)
    b = split_by_group(list(reversed(ITEMS)), lambda x: x, n_val=10, n_test=10, seed=1)
    assert {k: set(v) for k, v in a.items()} == {k: set(v) for k, v in b.items()}
