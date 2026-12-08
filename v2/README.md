# v2: Quantity schedules and how buyers respond

A fresh start. The plan lives in the design doc "Quantity Schedules and How Buyers Respond: v2 Plan"
(https://claude.ai/artifact/S9o8rEPmfvvZUzGaeynRNT). Nothing from the earlier project (../menuchoice)
is reused except the raw data files, copied here and checksummed in docs/raw_checksums.txt.

Layout
  data/raw/<market>/   raw files as downloaded, never edited
  docs/data_cards/     one data card per market (Phase 0)
  src/                 the package (written phase by phase)
  scripts/             one entry point per phase step
  tests/               tests per pipeline layer
  results/             outputs and the claims register

Phases: 0 audit -> 1 exhibits -> 2 schedules and order cycles -> 3 model-free estimates -> 4 model -> 5 economics.
Each phase ends at a gate written in the plan; the doc is updated at every gate.

Code in this folder is written with AI assistance (Claude); see the learning log for what was done by whom.
