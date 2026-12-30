# Crystal correctness on AKLR Pages

The Crystal site-data workflow publishes approved terminal results for AKLR
main/release runs. Crystal's GitHub Check continues to report on the tested
commit. [AKLR sender #241](https://github.com/AMD-AGI/AKLR/pull/241) ·
[Crystal submission and Checks #41](https://github.com/AMD-AI-CHIEF-OF-STAFF/Crystal/pull/41)

## Crystal export contract

Provide an HTTPS endpoint that accepts a read-only bearer token and returns a
bounded JSON snapshot of at most 100 recent public results.

```json
{
  "schema": 1,
  "runs": [
    {
      "result_id": "00000000000000000000000000000001",
      "commit_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "completed_at": "2026-12-10T12:00:00Z",
      "conclusion": "neutral",
      "model": "released/model",
      "tasks": [
        {"label": "GSM8K", "metric": "exact match", "score": 0.95, "samples": 20}
      ]
    }
  ]
}
```

Crystal owns public eligibility. Include real terminal main/release runs from
profiles approved for Pages. Exclude dry runs and PR submissions. Assign an
opaque, immutable export ID for each terminal result. Conclusions are
`success`, `neutral`, `failure` and `cancelled`. Include model labels and task
metrics only when approved for public release. Keep prompts, responses, internal
run identifiers and URLs, build metadata, traces and logs inside Crystal.

The publisher adds `include_superseded=1` to the request. When Resume produces
a new conclusion for the same attempt, Crystal returns the earlier opaque IDs
in `superseded_result_ids`. The publisher removes those rows and retains the IDs
so replaying an older snapshot cannot restore them. Separate attempts remain
in the history.

## Rollout

1. Deploy the Crystal export endpoint and configure its URL and token as
   `CRYSTAL_RESULTS_URL` and `CRYSTAL_RESULTS_TOKEN` in a protected
   `crystal-results-read` environment restricted to AKLR `main`. The submit-class
   runner must reach the endpoint and have Python 3. The fetch job passes only
   validated public JSON to the publish job.
2. Grant the existing protected `bot` environment access to write `site-data`.
   AKLR verifies every incoming SHA is on `main`, renders the `crystal` section
   (apart from the accuracy CI's `accuracy`, so neither replaces the other) and
   writes it with the same helper as the other dashboard publishers.
   [AKLR #319](https://github.com/AMD-AGI/AKLR/pull/319)
3. Dispatch **AKLR-crystal-site-data** on `main` after an approved Crystal run
   finishes. Check its SHA and conclusion against the Crystal Check and verify
   the dashboard after **AKLR-site** runs. A malformed snapshot fails before the
   data branch changes. Replaying a snapshot retains the newest 100 terminal
   results and avoids duplicate entries.
4. Set `AKLR_CRYSTAL_SITE_DATA_ENABLED=true` when the dashboard is ready for
   scheduled publication. The publisher and qualification schedule have
   separate controls.

The Crystal export endpoint is a companion rollout dependency.
