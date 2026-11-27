> ## Note
> This is a copy of the output from a ChatGPT response. It may contain references to things I said in a previous message which were not copied into this file.

> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

Yes. Hierarchical aggregation of embeddings is an established research area, and several approaches are directly relevant to your Steam map. What makes your experiment particularly interesting is that you're trying to represent an entire distribution of player opinions as a single point in semantic space.

I agree with your distinction between "games that play similarly" and "games that players talk about similarly." Neither is inherently a better objective. In fact, the latter may be better suited to the data you're collecting.

A game whose reviews overwhelmingly complain about combat probably should be closer to other games discussed in the same way, even if their underlying mechanics are different.

That suggests an important design principle: preserve the frequency of recurring opinions, but avoid letting generic opinions obscure the distinctive ones.

## 1. Relevant research

Here are the four research directions I'd investigate first.

[RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059?utm_source=chatgpt.com)

Sarthi et al., ICLR 2024

Probably the closest architectural match to your proposed hierarchical approach. RAPTOR embeds text chunks, clusters their representations, summarizes the clusters, and recursively builds higher-level representations.

The key difference is that RAPTOR retains a tree of representations for retrieval rather than compressing an entire collection into one vector. Its reported improvements concern retrieval and question answering, not game similarity, but the hierarchical architecture is transferable.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

ICLR Proceedings



Closest match

[BERTopic: Neural Topic Modeling with a Class-Based TF-IDF Procedure](https://arxiv.org/abs/2203.05794?utm_source=chatgpt.com)

Grootendorst, 2022

BERTopic embeds individual documents, groups related ones, and constructs interpretable topic representations. It supports hierarchical and multi-topic modeling.

Applied within each game, it could discover recurring themes such as combat, optimization, atmosphere, monetization, and story without requiring predefined categories.

Its c-TF-IDF representation is particularly interesting because it highlights terms that distinguish one group of documents from others.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

+1



[Deep Sets](https://arxiv.org/abs/1703.06114?utm_source=chatgpt.com) and [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html?utm_source=chatgpt.com)

Zaheer et al., 2017; Lee et al., 2019

These address exactly the abstract problem of turning an unordered collection of vectors into a meaningful representation.

Deep Sets establishes a general framework for permutation-invariant functions. Set Transformer uses attention to model relationships among set elements.

In principle, either could learn to aggregate hundreds of review embeddings into one game embedding without discarding the distribution's structure.

The caveat is that you'd need an objective to train the aggregator. Simply using an untrained Set Transformer would not improve clustering.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

+1



[k-LLMmeans: Summaries as Centroids for Interpretable and Scalable LLM-Based Text Clustering](https://arxiv.org/abs/2502.09667?utm_source=chatgpt.com)

Diaz-Rodriguez, 2025

This takes a different approach: instead of defining cluster centroids solely by numerical averages, an LLM generates a textual summary representing each cluster. The summary is then embedded and used for clustering.

For Steam reviews, that could turn hundreds of related comments into a concise representation of a recurring opinion, such as "Players praise the exploration but criticize the repetitive combat."

It also provides a mini-batch variant designed for scalable clustering.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



There is also research directly combining review embeddings and cluster-centroid embeddings for recommendations: [The Impact of Graph Structure, Cluster Centroid and Text Review Embeddings on Recommendation Methods](https://doi.org/10.1145/3765630?utm_source=chatgpt.com) (2026). It finds benefits from combining clustering with review information, although its recommendation objective differs from your visualization objective.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://vbn.aau.dk\&sz=32)

Aalborg University's Research Portal



## 2. An important mathematical subtlety

Before implementing hierarchical mean pooling, there's something worth pointing out:

Clustering reviews and then taking a frequency-weighted mean of their centroids gives exactly the same result as averaging every review directly.

For example, imagine one game's reviews form these groups:

Hypothetical game: 500 reviews

Combat complaints

300 (60%)

Exploration praise

125 (25%)

Technical problems

75 (15%)

If each cluster has a centroid \\(\mu_k\\) and contains \\(n_k\\) reviews:

\\[ v\_{\text{reviews}}=\frac{\sum_k n_k\mu_k}{\sum_k n_k} \\]

This is algebraically identical to the ordinary mean of all 500 review embeddings, provided the centroids are arithmetic means of the original vectors and aren't individually normalized before aggregation.

In other words, the hierarchy alone doesn't necessarily improve your representation. You need to do something different with the cluster centroids.

That's where things become interesting.

## 3. Frequency-aware, but not completely frequency-dominated

I would experiment with a family of aggregators that allow you to control how strongly repeated opinions influence each game's position:

\\[ v\_{\text{reviews}}(\alpha)= \operatorname{normalize} \left( \frac{\sum_k n_k^\alpha\mu_k}{\sum_k n_k^\alpha} \right) \\]

Where:

- \\(\alpha=1\\): Identical to ordinary mean pooling.
- \\(\alpha=0.5\\): Frequent opinions still dominate, but less strongly.
- \\(\alpha=0\\): Every discovered opinion cluster gets equal weight.

Opinion-frequency weighting

0.50

Equal cluster weights

Review-count weights

Combat complaints

46.6%

Exploration praise

30.1%

Technical problems

23.3%

Illustrative effective weights

Reset

I suspect a value around 0.5–0.8 might be worth trying. That's a hypothesis, not a research-backed optimal range.

This approach doesn't discard redundant feedback. It just prevents a very large opinion cluster from completely drowning out less frequently mentioned characteristics.

And because it's a post-processing step, you could test dozens of values without re-embedding a single review.

## 4. Two possible architectures for your Steam map

I think there's a meaningful distinction between clustering reviews within each game and discovering topics across all Steam reviews.

Approach A — Per-game review clustering

500 reviews for one game

Combat

Centroid

Exploration

Centroid

Performance

Centroid

Frequency-weighted aggregation

One game embedding → UMAP

Pros: Local, easy to parallelize, and compatible with your existing data. Cons: Each game discovers its own topics, so clusters may be inconsistent across games.

Approach B — Global review topics

Reviews from all Steam games

Discover common semantic topics

Combat

Global centroid

Exploration

Global centroid

Performance

Global centroid

Create each game's topic distribution

Game representation → UMAP

Pros: Comparable semantic dimensions across every game and an interpretable distribution of player opinions. Cons: More difficult to scale, and global topics may become too broad.

Approach B could be particularly interesting for your project because every game would effectively have an opinion profile.

You could even produce multiple maps using the same underlying reviews: one based on game-description similarity and another on patterns of player discussion.

You wouldn't necessarily have to hand-design the topics. You could discover a few hundred or thousand global semantic clusters from a representative review sample, then assign other reviews to the nearest clusters.

However, a topic-distribution vector would not be equivalent to your current text embeddings. A review criticizing combat and one praising combat might belong to the same topic but express opposite opinions. To preserve that distinction, the topics would need to account for sentiment as well as subject matter.

## 5. How feasible is this with 1.5 million documents?

An M5 Ultra with 64 GPU cores and 96 GB unified memory gives you considerable flexibility, but the main concern is still total token throughput.

For 1.5 million documents, the approximate token-processing requirements would be:

| Average tokens/document | Total tokens | Required throughput for 24 hours | For 7 days  |
| ----------------------- | ------------ | -------------------------------- | ----------- |
| 100                     | 150M         | 1,736 tok/s                      | 248 tok/s   |
| 250                     | 375M         | 4,340 tok/s                      | 620 tok/s   |
| 500                     | 750M         | 8,681 tok/s                      | 1,240 tok/s |
| 1,000                   | 1.5B         | 17,361 tok/s                     | 2,480 tok/s |

These are theoretical sustained rates. They don't account for tokenization, padding, batching inefficiency, loading, or post-processing. Actual embedding throughput needs to be benchmarked separately from generative LLM throughput.

I would not rule out 8B models on your hardware, but I would benchmark them on a 10,000-document sample before committing.

A 27B model is considerably harder to justify unless it demonstrably produces better clusters.

The good news is that once you have the review embeddings, the hierarchical aggregation experiments are relatively cheap. For 1.5 million 2,560-dimensional embeddings, raw float32 storage is approximately 15.4 GB. That fits comfortably within your machine's memory budget for many post-processing workflows.

## 6. What I'd actually implement first

I would prioritize a per-game mixture-of-centroids representation, using your existing embeddings.

1. Normalize review embeddings and cluster the reviews separately for each game, using a small number of clusters selected adaptively.
2. Compute each cluster's centroid and membership count.
3. Apply the frequency weighting described above.
4. Combine that representation with your existing 30/70 store-description weighting.
5. Compare nearest neighbors and UMAP output with your current mean-pooled map.

Then, as a second experiment, try global topic discovery on a representative sample of all reviews.

Crucially, I would preserve the full mixture of review centroids even if the final visualization uses only one vector per game. A single mean necessarily loses information about the distribution; retaining multiple centroids gives you the option of defining a more sophisticated game-to-game distance later, such as optimal transport between weighted review clusters.

That last direction might ultimately be more interesting than any embedding-model upgrade. It allows you to compare distributions of player opinions, rather than forcing every game into one semantic average.

For your 2026 refresh, my preference would be to keep Qwen3-Embedding-4B as the established baseline, experiment with hierarchical review aggregation independently, and only switch models if the new model measurably improves the resulting neighborhood relationships.

The important distinction is that hierarchical aggregation is well researched, but there is not a universally superior hierarchical pooling algorithm for unsupervised semantic mapping. The best approach depends on which relationships you want the map to preserve.
