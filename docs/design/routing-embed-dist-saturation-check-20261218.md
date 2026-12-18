# Routing embedding distance: Step 0 audit

Source: `d9aea9b638a4b539c31b2716e7be32453c5b87dc`. Verdict: **STOP_NO_MULTISTEP_CONSUMER**. No live MemRL, SkillBank, or AutoPilot path found uses embedding distance as a multi-step progress or cost signal. Stop here; no waypoint planner is implemented. The future gate remains `EVAL-FACTORIO-T5-VERIFIER-PILOT-1`.

MemRL and routing use cosine/FAISS scores to select and rank neighbors for the current query, including Q-weighted ranking and similarity floors; SkillBank uses them for retrieval and duplicate merging. The graph selects a nearest cluster. The learned bilinear head produces option logits, not embedding distances.

AutoPilot coverage pressure is a noteworthy near miss: it averages `StrategyEntry.similarity_score` and computes negative log density for proposal shaping. That field is an adjusted reciprocal-rank fusion of FAISS and BM25 rankings, validity and staleness, not raw embedding distance; it describes one current neighborhood rather than progress across steps or an accumulated cost. The pairwise embedding diversity metric is optional measurement; the former multi-trial stall detector was deleted. See the JSON receipt for source locations, consumers and classifications.
