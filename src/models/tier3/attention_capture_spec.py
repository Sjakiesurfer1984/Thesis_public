"""Tier 3 attention capture: integration specification.

This file documents the contract between Tier 3's model and the attention
graph writer. Tier 3's model is now implemented (src/models/tier3/model.py).
When the real Tier 3 model is built, it must satisfy this interface for the
attention capture to work.

THE CONTRACT
------------
Tier 3's model must expose a method `forward_with_attention()` that returns
both the prediction and the raw attention weights:

    class Tier3LatentTGN(nn.Module):
        def forward(self, x, memory, time_encoding):
            # ... returns predictions only, used during training
            return predictions

        def forward_with_attention(self, x, memory, time_encoding):
            # ... returns predictions AND the attention weight tensor
            # The attention tensor has shape (num_heads, N, N) where N is
            # the number of stocks. Each value is the softmax output: a
            # float between 0 and 1, with rows summing to 1.
            return predictions, attn_weights

    The reason for two methods rather than an optional flag: during training,
    capturing attention weights adds memory overhead (the (4, 275, 275) tensor
    must be retained rather than freed after the backward pass). Using a
    separate method makes the cost explicit and prevents accidentally capturing
    during training where it is not needed.

INTEGRATION IN train_unit.py
----------------------------
During the TEST-PERIOD evaluation pass (not during training), the train_unit
uses forward_with_attention() and feeds the weights to the writer:

    from src.common.attention_graph.writer import AttentionGraphWriter

    # At evaluation time (after training is complete for this checkpoint):
    writer = AttentionGraphWriter(
        storage=storage,
        db_conn=manifest_conn,  # reuse the manifest's Postgres connection
        tickers=tickers,
        seed=job.seed,
        checkpoint_idx=job.checkpoint_idx,
        top_k=10,
    )

    model.eval()
    with torch.no_grad():
        for day_idx, day in enumerate(test_days):
            x, y = day_tensor(day)
            pred, attn_weights = model.forward_with_attention(x, memory, time_enc)
            # attn_weights: (4, N, N) tensor, detached, on CPU
            writer.record(
                trading_day=day_to_date(day),
                day_index=day_idx,
                attn_weights=attn_weights.cpu().numpy(),
                vix_close=vix_values.get(day),
                regime=regime_labels.get(day),
            )
            # ... also compute predictions and metrics as usual

    writer.flush()  # writes remaining batch to Postgres + dense archive to MinIO/S3

WHAT GETS STORED
----------------
Per (seed, checkpoint) combination:

1. Dense archive in object storage:
   Key: attention_graphs/tier3/seed{s}/checkpoint{c}/dense.npz
   Contains: (num_days, 4, N, N) float16 tensor, date strings, ticker list
   Size: ~430 MB per seed for 740 days and 275 stocks (float16, compressed)

2. Sparse edges in Postgres:
   Table: attention_graph_edges (via attention_graph_meta foreign key)
   Contains: top-10 attention targets per stock per head per day
   Rows: ~8 million per seed (10 targets * 4 heads * 275 stocks * 740 days)
   Queryable by: source stock, target stock, date, regime, head

WHY TWO LAYERS
--------------
The dense archive answers: "I need the complete attention matrix for day X."
The sparse table answers: "Which stocks did AAPL attend to during the
COVID crash?" The first is bulk reconstruction; the second is targeted
querying. Both are needed: the sparse table cannot reconstruct the full
matrix (only top-10 edges are stored), and the dense archive is too large
to scan for ad-hoc queries (430 MB per seed, no indexing).

REGIME LABELS
-------------
The VIX-based regime classification from the thesis (Section 3.6.2) is
applied during evaluation and stored as a string label on each day:
- 'low_vol': VIX below its long-term median
- 'high_vol': VIX above its long-term median
- 'transition': within 20 trading days of a regime boundary crossing

This labelling enables the visualisation question the thesis actually asks:
"does the inferred attention graph rewire during regime transitions, and
does it rewire faster than the rolling correlation graph (Tier 2)?"
"""












