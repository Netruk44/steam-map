
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Reviews behind the persistent relationships, and bounded map v2

[Open bounded map v2](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v2/report/index.html) · [Read the review evidence](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v2/report/evidence.html) · [Compare coverage with v1](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v2/report/comparison.html).

V2 contains **all 20,500 eligible stored reviews for the same 63 games**, yielding 54,661 sections. It publishes the completed full-bank analysis under an explicit version name, retaining both representations, all five UMAP seeds, three mapped bootstrap panels, and the existing original-space rankings. It does not regenerate models or choose a favorable map seed. The v1 pilot and existing production map are preserved.

The new evidence report covers seven pairs: NPLH/Dungeon Brewmaster, Stardew/Satisfactory, GTA V Enhanced/CS2, the historical DSP/NPLH question, and three related-game controls. It offers complete review texts, section boundaries, exact review-deletion effects, and representative passage matches. Selected games link directly to the relevant cases from the map controls. No annotation forms are required.

## Shared language is a recurring explanation, with different strengths in different cases

### No Place Like Home / Dungeon Brewmaster

Whole-review cosine is **0.92492**, with Dungeon Brewmaster fifth for NPLH and NPLH twenty-fourth for Dungeon Brewmaster. Section reconstruction raises cosine to **0.96933**, making those ranks fourth and fifth, respectively.

The closest passage pair is a literal period in each game: NPLH review `202936926` and Dungeon Brewmaster review `85327128`. Other very close pairs are “It's fun” / “Its really fun”, “Cool Game” / “Cool game with lots of potential!”, and similar bug complaints. These are genuine text matches but weak evidence of shared gameplay.

Longer passages show a more substantial recurring theme, still largely about the review experience rather than mechanics:

- NPLH `116794820` says it has potential but was rushed out of early access; Dungeon Brewmaster `42380575` says early access has potential and anticipates more content. Passage cosine **0.836** despite different recommendation polarity.
- NPLH `118985271` and Dungeon Brewmaster `69805292` both discuss enjoying a buggy game despite imperfect graphics. Cosine **0.815**.
- NPLH `170328382` changes its recommendation while waiting for fixes; Dungeon Brewmaster `42374091` conditions a stronger recommendation on fixes. Cosine **0.809**.

The effect is distributed. The largest single-review removal lowers the section-profile cosine by just **0.00040**. Removing the five individually most supportive reviews from **each** game jointly lowers it by **0.00336**, yet Dungeon Brewmaster stays fourth for NPLH. The reciprocal rank moves from fifth to seventh. This is a targeted post-result sensitivity check, not a general outlier test.

The reviews responsible for the *change between constructions* are often longer and more specific, rather than just those short generic reviews. Dungeon Brewmaster `43592288` describes its fantasy bar, recipe mixing, performance, bar height and physics problems. Its whole-review cosine to the fixed NPLH whole profile is **0.561**, while its reconstructed six-section vector scores **0.807** against that same profile. NPLH `207127548`, a six-section cleanup/farming review, moves from **0.500 to 0.824** against the fixed Dungeon Brewmaster whole profile. Splitting preserves the words but materially changes the resulting embedding geometry. This supports inspecting reconstruction and shared review language; it does not establish a single causal topic.

### Stardew Valley / Satisfactory

Satisfactory remains third for Stardew under both constructions, with cosine **0.96072 → 0.97317**. Their closest short passages are generic praise and descriptions of a fun time sink. A more specific shared strand concerns relaxing play, friends, and building: Stardew review `152387127` recommends it to people who enjoyed builder games; Satisfactory `151473837` describes a fun, chill game with friends.

Longer matches add shared experiences around long playtimes, continuing to discover things, co-op play and developer updates. For example, Stardew `152259315` mentions 220 hours and a co-op farm; Satisfactory `151517678` mentions playing for 69 hours, mostly with a friend. These are relevant experiences, but do not imply the games have the same core mechanics.

Removing the five most supportive reviews per game moves the section-profile rank from third to sixth. This alone does not identify bad sources: the analogous deletion also moves the genuine Stardew/Sun Haven control from first to third (and first to seventh under whole-review pooling). Targeted deletions can perturb legitimate relationships too.

### GTA V Enhanced / Counter-Strike 2

CS2 is third for GTA V Enhanced under both methods. There is identifiable common content: cheating, anti-cheat, broken updates and frustration with online play. GTA `189417592` and CS2 `193320393` discuss cheaters and bans; GTA `201293964` and CS2 `195572618` complain that developers do not address cheating.

There is also clear review-format contamination: shared checkbox “Audio” and “Game Time” sections have **identical text/vectors**, and both games contain the familiar pet-the-cat art. The longer-passage view surfaces these too; a minimum token count is not an informativeness filter. Removing the targeted reviews leaves CS2 third for GTA, so one copied template is not a sufficient explanation of the overall rank.

### DSP / NPLH, revisited on the expanded population

This is weaker than the prominent odd relationships: NPLH is twentieth for DSP with whole reviews and fourteenth with sections. DSP is thirty-sixth/thirty-seventh for NPLH. Longer matched passages emphasize time played, being hooked, and quality-of-life wishes. One pair mentions roughly **37 hours in both texts**, with cosine **0.836**. That is useful evidence of the embedding's sensitivity to review language and incidental details, but not proof this pair causes the game relationship.

The earlier factory-addiction/motion-sickness diagnostic was **Factorio/NPLH**, not DSP/NPLH; the two cases remain separate.

## Controls distinguish generic overlap from useful gameplay evidence

The three controls contain generic praise too. Their longer passages also provide more recognizable shared mechanics:

- **NPLH/Fresh Start:** cleaning games and trouble watering plants at particular angles. The latter pair (`190603581` / `195132844`) scores **0.849**. Motion-sickness discussions also match; these can be relevant to experience without identifying the genre.
- **Stardew/Sun Haven:** farming, mining, adventuring, towns, and different playstyles (`152077042` / `152547686`, **0.782**).
- **Satisfactory/Factorio:** production, factories, planning infrastructure, min-maxing and substantial playtime (`151628295` / `211832350`, **0.819**). The shared “factory must grow” slogan also matches perfectly, illustrating why exact text overlap still needs context.

Highest cosine is not a semantic-quality ordering. A generic or copied passage can score above a more meaningful gameplay match.

## The cosine increase is cohort-wide

Across all **1,953 unordered game pairs**, every section-profile cosine is higher than its whole-review counterpart:

| Off-diagonal game cosine | Whole | Sections |
| --- | ---: | ---: |
| Mean | 0.8810 | 0.9344 |
| Median | 0.8864 | 0.9370 |
| 10th–90th percentile | 0.8178–0.9367 | 0.9016–0.9622 |

Section reconstruction produces a more concentrated set of game vectors in this cohort. A higher absolute cosine therefore provides little evidence of a better match. This is consistent with a larger shared component, including the generic review language visible above. It does not establish that generic language is the only source of that component, nor that all similarity to reviews about bugs or co-op is undesirable.

This motivates a bounded numerical follow-up: examine common-component correction or informativeness weighting while preserving the full bank, comparing the same odd pairs **and** related-game controls. No such correction is applied to v2; its geometry remains directly comparable to the preceding full-bank analysis.

## How the evidence is calculated

For unit review vectors, the game profile is the normalized mean. Its pair cosine equals the mean of every cross-review cosine divided by the product of the two mean-vector norms. A maximum passage or review match is not this score. In NPLH/Dungeon Brewmaster, even the largest single whole-review pair accounts for only **0.0075% of the unnormalized cross-review sum**. This fraction describes that sum; it is not a semantic relevance measure.

Individual deletion effects directly recompute and normalize the remaining game mean. The report ranks the eight largest positive effects per side. A separate joint sensitivity check removes up to five such reviews per side, holding all other game profiles fixed, and compares its score drop with 100 matched random deletions of the same source counts. Selection is post hoc and the results are descriptive, not significance tests.

An exact symmetric decomposition allocates the section-minus-whole cosine change over both games' reviews, including normalization. The terms add to the observed change; the eight largest absolute terms per side are shown. They are accounting terms, **not** independent causal or deletion effects.

Passage examples are ranked greedily by cosine, with distinct review IDs and exact passage text on each side. A second display requires at least 24 content tokens on **both** sides. This display-only length filter changes no profiles or weights. Complete source offsets, review IDs and document hashes remain in the JSON.

The implementation uses explicit NumPy reductions for cross-cosines. The macOS BLAS path emitted a floating-point warning on bounded finite inputs during the first exploratory calculation; the saved final results use the explicit reduction and reject non-finite outputs.

## Publication and verification

`outputs/bounded-map-v2` copies the numerical analysis and map exports and publishes a separately titled report. Large frozen generation artifacts use relative symlinks to `../bounded-map-all`; retain that directory. `publication.json` records source-run hashes, the prior successful verification, all links and copied files. The main HTML embeds its map data and Plotly runtime and opens offline. It is a versioned view of the completed full-bank experiment, not another generation run.

The numerical checks cover exact source membership, thirteen source profiles, forty UMAP fits and their neighborhood metrics, native prompts, vector/token hashes and sampling controls. The added evidence audit independently replays the reported individual deletions, joint deletions and resulting ranks, additive identities, and distinct-source passage rankings. The four new numerical tests cover deletion renormalization, additive closure/symmetry, passage source ownership and a known cosine geometry. Existing numerical/projection tests also pass. Additional mocked controls check evidence links for every game/draw/seed/neighborhood state; no browser visual QA is claimed.

Reproduce using existing environments:

```sh
# From 12_plotly-map; models are not invoked:
.venv-map/bin/python analyze_relationship_evidence.py --base outputs/bounded-map-all
.venv-map/bin/python publish_bounded_map_v2.py \
  --source outputs/bounded-map-all --output outputs/bounded-map-v2
.venv-map/bin/python verify_bounded_map.py --base outputs/bounded-map-v2 \
  --node /Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node \
  --llm-python ../06_review-segmentation/.venv-llm/bin/python \
  --embedding-python ../02_embeddingdataset/.venv/bin/python
```

Publishing requires a new output directory to protect existing versioned results. Retokenization during verification loads tokenizers, not model weights.
