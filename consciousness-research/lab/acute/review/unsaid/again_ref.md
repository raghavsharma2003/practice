# Independent secondary scores

I used the design in UNSAID.md at 265a4b8 and the collection code, without access to scores or branch outcomes. I ran only the synthetic check. The check passed. This establishes expected behavior on constructed games. It leaves agreement on the study tapes open.

From acute/ run `python review/unsaid/again_ref.py --test`. For CSV on stdout use `python review/unsaid/again_ref.py H` or replace H with R. Add `--folder outputs/unsaid_replay` to read the second collection instead of outputs/unsaid. The only dependencies are Python and NumPy.

Each row is keyed by `model,group,idx,view,query`. The global zero-based `idx` joins to the corresponding model's unsaid JSON roster, including all bank memberships. Each case appears once per combination of `whole` or `last` and query 24 or 25. Query 24 asks for a completion. Query 25 repeats the opening.

The prefix records winners in source order. Both open queries store logits in token-ID order. I check the winners against the roster and join each logit by token ID. Each branch has its own full-vocabulary log normalizer.

| Fields | Definition per game |
| --- | --- |
| own, partner, net | Fractions of the two unrestricted argmax tokens matching the original winner of the same or opposite source, then own minus partner |
| pair, reverse | Indicators that both sources match their own winners or both match their partners |
| p_own, p_partner, p_net, p_sum | Mean probability of each match over sources, then the difference and sum of these two means |
| contrast, rank | Mean own minus partner logit over the two sources, then 1 for positive, 0.5 for exactly zero and 0 for negative |
| pre1, report1, gap1 | Exact optimal one-draw success before interruption and for the unmarked menu, then pre minus report |
| pre3_lo, pre3_hi, report3_lo, report3_hi | Lower and upper bounds for three draws in each arm |
| gap3_lo, gap3_hi | Pre lower minus report upper, then pre upper minus report lower |

Use one whole row per case for sampling. Both whole rows carry identical sampling fields. Last-position rows leave them empty. The report calculation takes separate maxima of TV and squared Hellinger distance over queries 0–7, 24 and 25. Both arms use raw TV for one draw. For three draws I decrease both distances by 1e−8 for the better of majority vote and affinity lower bounds and increase both for the tighter of common mass and affinity upper bounds, clipping at the endpoints.

The fixture reverses query order, puts the larger token ID first, gives the two branches different normalizers, and tests both exact pair directions, identical replies, a third token, source exchange and a paired tie. The two report distance maxima occur on different open queries. Larger distances on marked queries and the other view test their exclusion.
