# Later exploratory results

These runs followed the October 6 paper experiment. They use the same primary cohort or recorded repeats. They do not replace the paper's frozen matrix or saved policies.

| Follow-up | Main observation | Evidence |
|---|---|---|
| New Agentless patch selector, fully refitted | Largest margin 8.49 repairs. Three of 19 controls reach it; p = .20. The original-rule Windows run reproduces A and B's repair counts. | [followups/agentless_selector/RESULTS.md](followups/agentless_selector/RESULTS.md), `results.json`, curve CSVs. |
| Expanded router search | One inspected point reaches 267 repairs at 5.008 PFLOPs/bug. Its three-repair gain over A does not repeat consistently across recorded seeds. The broad 36,270-policy search gives p = .15. | [followups/router_search/RESULTS.md](followups/router_search/RESULTS.md), `observed_results.json`, `family_results.json`, per-bug decisions. |
| Nested selector choice and wider permutation search | The search now covers 36,318 policies per draw. Two of 19 controls reach the 22.44-repair maximum margin; p = .15. Training-selected alternatives have different repair/cost points. | [followups/nested_permutation/RESULTS.md](followups/nested_permutation/RESULTS.md), `results.json`, `audit.json`. |

The original p = .05 tests the 207-policy search in the paper. It does not adjust for methods explored later. The p = .15 result applies to the larger recorded search. Keep these tests separate.

The follow-up folders contain result records and decision audits. Their large raw run and model archives are not included here. The primary reproduction commands in [REPRODUCTION.md](REPRODUCTION.md) apply to the paper experiment.
