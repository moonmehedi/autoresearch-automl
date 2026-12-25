from moon_tune.agents.roles import finalize_config
from moon_tune.core.search_space import KARPATHY_STARTING_CONFIG, SearchSpaceBuilder
from moon_tune.settings import NANOCHAT_DIR

SPACE = SearchSpaceBuilder(NANOCHAT_DIR / "train.py").build_configspace()
CMA_CAND = dict(KARPATHY_STARTING_CONFIG)


def test_fills_clips_and_snaps():
    cfg, notes = finalize_config({"DEPTH": 99, "MATRIX_LR": "0.03", "HEAD_DIM": 100, "DEVICE_BATCH_SIZE": 64,
                                  "TOTAL_BATCH_SIZE": 65536, "WINDOW_PATTERN": "XXXX", "BOGUS": 1}, CMA_CAND, SPACE)
    assert cfg["DEPTH"] == 24                         # clipped to the upper bound
    assert cfg["MATRIX_LR"] == 0.03
    assert cfg["HEAD_DIM"] == 128                     # nearest power of two
    assert cfg["TOTAL_BATCH_SIZE"] == 64 * 2048       # raised to DEVICE_BATCH_SIZE * 2048
    assert cfg["WINDOW_PATTERN"] == CMA_CAND["WINDOW_PATTERN"]
    assert cfg["EMBEDDING_LR"] == CMA_CAND["EMBEDDING_LR"]   # missing -> CMA-ES candidate
    assert set(cfg) == {hp.name for hp in SPACE.values()}
    assert any("BOGUS" in n for n in notes) and any("EMBEDDING_LR missing" in n for n in notes)
