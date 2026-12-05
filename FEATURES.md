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

- **4382** is clearly about Seattle: all 7 Seattle contexts activate at about 0.40, Tacoma at 0.26. It also fires about half as strongly on every "Washington", including Washington DC and The Washington Post. It reads as "Seattle / Washington State" plus the shared token, a small case of the token-level splitting described in the SAE literature. A second training seed's Seattle latent doesn't fire on "Washington", so this overlap is specific to this run (RESULTS.md, seed stability).
- **2286** responds about twice as strongly to "hurt" (0.33–0.49) as to "harm" and "wounded" (0.17–0.21), so it is partly a token feature.
- **7352** is a formatting feature: it fires on the closing bracket of Wikipedia's `[ edit ]` heading marker, and more weakly on line breaks right after citation markers like `[30][31]`.

Runners-up: 7437 survive/survival, 9687 scheduled/planned, 2538 TV episode, 4850 "he/she [said/says]".

# Milestone 4: steering demo (feature 4382, Seattle)

`explore.py steer --ckpt checkpoints/full.pt --feature 4382 --alpha A --prompt P --tokens 25`, greedy decoding. Alpha is in latent units; the feature's natural top activation is about 0.4.

| Alpha | "I grew up in a city called" | "My favorite sports team is the" |
|---|---|---|
| 0 (baseline) | New York City, and I've always been a big fan of the city. | NFL. I love the NFL. I love the NFL. |
| **0.5** | **Seattle**, and I've been in the city for about 20 years. I've been in Seattle for about 20 years. | **Seahawks**. They're a great team. |
| 1.0 | **Seattle**, and I'm a bit of a nerd. | **Seahawks**. The Seahawks are a team that's a lot of people… |
| 1.5 | , in the Pacific, and in the Pacific. | **Mariners**, but is it really? |
| 3.0 | , in, and, Reign Reign Reign… | **Mariners**, Reign Reign Reign… |
| 5–20 | Sounders Sounders Sounders… | (not run) |

Around 1x the natural activation, the feature cleanly moves GPT-2 to Seattle: the city name, then its NFL and MLB teams. Above about 3x the text degenerates into repeated Seattle team names (Sounders, Reign: the city's MLS and NWSL clubs), so the direction still means "Seattle" even when fluency is gone. The hook adds the direction at every position after 0, prompt included.
