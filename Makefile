# Arena wake-word bench - akylai.  Run `make help` for targets.
# Override any variable: `make bench DET=my.module:factory TAG=mine DEVICE=cuda`

PY        ?= python
HF_DATASET ?= kyrgyz-ai/ww-akylai-benchmark   # the published benchmark (1000 pos + 1500 hard-neg, clean)
PODCAST   ?= data/neg/ru                       # un-augmented negative stream for FP/hour
EVALSET   ?= evalset                           # frozen, pre-augmented set (arena mode; built by `make freeze`)
DET       ?= energy                            # detector: energy | encoder-cosine | your.module:factory
TAG       ?= $(DET)                            # name shown on the leaderboard
DEVICE    ?= cpu
PODCAST_URL ?= https://www.youtube.com/watch?v=LpNtIYvo3Sw

.PHONY: help install test data corpora bench freeze bench-frozen leaderboard clean

help:
	@echo "Arena wake-word bench (akylai) - targets:"
	@echo "  make install       install Python deps"
	@echo "  make test          fast offline self-test (metrics + ranking, no audio/network)"
	@echo "  make data          download the benchmark ($(HF_DATASET)) + the podcast"
	@echo "  make corpora       download DEMAND noise + OpenSLR RIR for augmentation (~1.9 GB)"
	@echo "  make bench         score a detector (on-the-fly augmentation) -> results/<TAG>.json"
	@echo "  make leaderboard   rank every results/*.json -> LEADERBOARD.md"
	@echo "  make freeze        (maintainer) render the shared frozen eval set -> $(EVALSET)"
	@echo "  make bench-frozen  score against the frozen eval set (arena submissions)"
	@echo "  make clean         remove cache/ and the local evalset/"
	@echo ""
	@echo "Try a detector:  make data && make corpora && make bench DET=your.module:factory TAG=you && make leaderboard"

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m tests.test_pipeline

# Pull the benchmark clips (-> data/pos, data/hard_neg/<word>/) and the podcast (-> data/neg/ru).
data:
	$(PY) scripts/prep_hf_dataset.py --repo $(HF_DATASET)
	$(PY) scripts/fetch_youtube.py --out $(PODCAST) "$(PODCAST_URL)"

# Real augmentation corpora (environmental noise + room impulse responses).
corpora:
	$(PY) scripts/fetch_corpora.py

# Score a detector on the clips + podcast, augmenting on the fly from the corpora.
bench:
	$(PY) -m wake_bench.bench --pos data/pos --hard-neg data/hard_neg --neg $(PODCAST) \
	    --noise --noise-dir data/noise --rir-dir data/rir \
	    --detector $(DET) --tag $(TAG) --device $(DEVICE)

leaderboard:
	$(PY) -m wake_bench.leaderboard

# --- arena (frozen eval set: identical audio for everyone, so places compare across machines) ---
freeze:
	$(PY) scripts/freeze_evalset.py --pos data/pos --hard-neg data/hard_neg \
	    --noise-dir data/noise --rir-dir data/rir --out $(EVALSET)

bench-frozen:
	$(PY) -m wake_bench.bench --evalset $(EVALSET) --neg $(PODCAST) \
	    --detector $(DET) --tag $(TAG) --device $(DEVICE)

clean:
	rm -rf cache $(EVALSET)
