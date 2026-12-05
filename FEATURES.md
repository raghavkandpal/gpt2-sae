# Milestone 3: five named features

From `explore.py top` on `checkpoints/full.pt` (lr 4e-4 run): 2,000 fresh contexts, 300 features spread across the frequency ranking, top 20 contexts each. The page is `checkpoints/full_features.html` (gitignored). Activations are in the SAE's latent units; the brackets mark the token with the highest activation.

| Feature | Fires on | Name | Top activations |
|---|---|---|---|
| 4382 | 0.064% | **Seattle (and the word "Washington")** | "lived in [Seattle]" 0.41, "trade with [Seattle]" 0.41, "attending [Tacoma] middle schools" 0.26, "The [Washington] Post" 0.23 |
| 1905 | 0.113% | **Mobile devices** | "trial for our [iPad]" 0.35, "Air-sized [laptop]" 0.34, "with your [mobile] device" 0.31, "Requires iOS equipped [device]" 0.23 |
| 11088 | 0.273% | **Sufficiency: "enough to"** | "doesn't have [enough] mass to burst" 0.36, "large [enough] to handle" 0.33, "[sufficient] experience" 0.30, "[insufficient]ly enriched" 0.28 |
| 2286 | 0.023% | **Hurt / harm** | "wolves don't [hurt] humans" 0.49, "I'll [hurt] some people" 0.47, "[harmed] fish populations" 0.20, "Americans are [wounded]" 0.19 |
| 7352 | 1.205% | **End of a Wikipedia section heading** | "See also [ edit [ ]]" 0.38, "Reception [ edit [ ]]" 0.33, "History [ edit [ ]]" 0.32, and the line break after citation markers |

## Notes

- **4382** is clearly about Seattle: all 7 Seattle contexts activate at about 0.40, Tacoma at 0.26. It also fires about half as strongly on every "Washington", including Washington DC and The Washington Post. It reads as "Seattle / Washington State" plus the shared token, a small case of the token-level splitting described in the SAE literature.
- **2286** responds about twice as strongly to "hurt" (0.33–0.49) as to "harm" and "wounded" (0.17–0.21), so it is partly a token feature.
- **7352** is a formatting feature: it fires on the closing bracket of Wikipedia's `[ edit ]` heading marker, and more weakly on line breaks right after citation markers like `[30][31]`.

Runners-up: 7437 survive/survival, 9687 scheduled/planned, 2538 TV episode, 4850 "he/she [said/says]".
