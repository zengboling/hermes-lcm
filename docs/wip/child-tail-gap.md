# WIP: tool results missing from the native compressor's summary

Status: superseded. Delegate children are to be compacted by LCM itself; no
implementation was written on this branch.

Findings on Hermes d8778557d3:

- `_plan_compaction_window` prunes the whole transcript, then `summary_view`
  restores originals only for the summarized window `[start, end)`.
- Pruned head rows, pruned tail rows and tail rows demoted later by
  `demote_stale_tail_tools` (lean mode, all but the newest 6 tool rounds, at
  least 1500 chars) are therefore in neither the summary input nor the context.
- `_generate_summary` derives more than the prompt from its `turns`: summary
  budget, skill markers, task snapshot, anchor index, recovery footer count and
  `data_use`. Adding rows there changes all of them, not only the input text.
- Oversized input is sampled by record in 8 slices, so added rows can displace
  user and assistant records.
- The background pass skips turn-end passes for children, and the native
  compressor built by the plugin has `prepared_compaction = None`.
