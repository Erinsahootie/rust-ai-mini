import json, os
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
D = json.load(open("rust_cycle7_prereg.json"))

def test_positions_arithmetic():
    assert D["aio_12k_positions"] == 12000 * 8 * 128
    for arm in ("R1_fold_phase2B", "R2_continue_12k", "R3_from_scratch_matched"):
        a = D["arms"][arm]
        assert a["positions"] == a["steps"] * a["batch"] * a["seq"], arm
    # R3 matches 12k budget; R2 is Tok-B-sized (1/10 of 12k)
    assert D["arms"]["R3_from_scratch_matched"]["positions"] == D["aio_12k_positions"]
    assert D["arms"]["R2_continue_12k"]["positions"] * 10 == D["aio_12k_positions"]

def test_recipe_and_bars():
    mix = D["recipe"]["row_mix_batch8"]
    assert sum(mix.values()) == 8 and mix["spm_fim"] > mix["l2r"] > mix["psm_fim"]
    b = D["bars"]
    assert b["k1_suffix_gain_min_each"] == 0.02  # same K bar as Tok
    base = D["baselines_sandbox_phase1_600step"]["spm_suffix_gain"]
    assert base["empty"] < b["k1_suffix_gain_min_each"]  # baseline fails K1
    assert D["training_run"] is False and D["default_format_unchanged"] == "psm"

if __name__ == "__main__":
    test_positions_arithmetic(); test_recipe_and_bars(); print("2/2")
