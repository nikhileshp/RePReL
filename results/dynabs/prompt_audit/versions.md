# Start graphs of the three prompt versions against D-FOCI

Per candidate, D-FOCI by name (Box World: RePReL spec), every target including R and β; per generation the mean over its candidates; median [min–max] over generations. `*`: a generation that failed (its candidates are those written before the failure). Script: `scripts/dynabs_prompt_versions.py`.

| domain | operator | prompt | generations | candidates | precision | recall | R/β recall | edges per candidate |
|---|---|---|---|---|---|---|---|---|
| taxi | pickup | v1 | g0 g1 g2 | 9 | 0.56 [0.49–0.60] | 0.70 [0.70–0.73] | 0.00 [0.00–0.50] | 13.7 |
| taxi | pickup | reward-parent | g0 g1 g2 | 9 | 0.53 [0.53–0.53] | 0.88 [0.76–0.91] | 0.83 [0.83–0.83] | 18.3 |
| taxi | pickup | v2 | g0 g1 g2 | 9 | 0.53 [0.52–0.56] | 0.88 [0.85–0.88] | 0.83 [0.67–0.83] | 18.7 |
| taxi | drop | v1 | g0 g1 g2 | 9 | 0.46 [0.46–0.47] | 0.74 [0.70–0.74] | 0.00 [0.00–0.00] | 14.7 |
| taxi | drop | reward-parent | g0 g1 g2 | 9 | 0.29 [0.29–0.39] | 0.78 [0.70–0.81] | 0.00 [0.00–0.33] | 22.0 |
| taxi | drop | v2 | g0 g1 g2 | 7 | 0.27 [0.26–0.27] | 0.89 [0.85–0.89] | 0.50 [0.33–0.50] | 29.5 |
| office | pickup | v1 | none | — | — | — | — | — |
| office | pickup | reward-parent | g0 g1 g2 | 9 | 0.52 [0.50–0.56] | 0.75 [0.75–0.75] | 0.50 [0.33–0.50] | 11.7 |
| office | pickup | v2 | g0 g1 g2 | 9 | 0.62 [0.59–0.63] | 0.79 [0.79–0.88] | 0.33 [0.33–0.67] | 10.7 |
| office | deliver | v1 | none | — | — | — | — | — |
| office | deliver | reward-parent | g0 g1 g2 | 9 | 0.47 [0.46–0.52] | 0.78 [0.74–0.89] | 0.50 [0.50–0.67] | 15.0 |
| office | deliver | v2 | g0 g1 g2 | 9 | 0.47 [0.44–0.52] | 0.67 [0.67–0.70] | 0.33 [0.33–0.33] | 13.0 |
| boxworld | pick_key | v1 | none | — | — | — | — | — |
| boxworld | pick_key | reward-parent | g0 g1 g2 | 9 | 0.18 [0.15–0.22] | 0.41 [0.37–0.41] | 0.67 [0.50–0.67] | 21.3 |
| boxworld | pick_key | v2 | g1 g2* | 6 | 0.23 [0.20–0.26] | 0.50 [0.48–0.52] | 0.67 [0.50–0.83] | 20.0 |
| boxworld | unlock | v1 | none | — | — | — | — | — |
| boxworld | unlock | reward-parent | g0 g1 g2 | 9 | 0.17 [0.15–0.18] | 0.44 [0.37–0.56] | 0.83 [0.67–1.00] | 23.0 |
| boxworld | unlock | v2 | g1 | 3 | 0.12 [0.12–0.12] | 0.33 [0.33–0.33] | 0.33 [0.33–0.33] | 25.0 |
