# What does the cabin feature measure?

Submitted v7 uses HasCabin, a flag for a recorded cabin. Proposed v8 keeps this flag and adds three categorical inputs to the logistic half of its blend. The [feature builder](run.py) takes the first whitespace-separated token in Cabin.

| Input | Meaning | Example for C62 C64 |
| --- | --- | --- |
| Deck | First character | C |
| ParityBySex | Passenger sex and parity of the first number | male-even for a male passenger |
| CabinBand | Number up to 30, 31–60, 61–90, or above 90 | high (61–90) |

These features describe an approximate location. The band labels refer to cabin numbers. They do not give a physical distance, elevation, or a passenger's actual position during evacuation. A route estimate would require deck plans, cabin coordinates, access points, and assumptions about which routes were usable.

| Coverage | Train | Test |
| --- | ---: | ---: |
| Passengers | 891 | 418 |
| Cabin recorded | 204 | 91 |
| First token includes a number | 196 | 86 |
| Cabin field has multiple tokens | 24 | 17 |

Only 4 of 218 third-class test passengers have a recorded cabin, versus 80 of 107 in first class and 7 of 93 in second class. Multi-token values can denote multiple cabins or a split designation. For example, F G63 produces deck F and unknown parity and number band. The current parser misses a later number for three test passengers.

## Contribution in the proposed v8 model

In the [matched comparison](../../results/five_ideas_confirmation_folds.csv), subtracting party_port accuracy from three gives +0.24 percentage points on ordinary splits and +0.18 on grouped splits, averaged over seeds 97–106. The only added inputs were the three listed above. This is evidence about the combined features, not about actual distance.

The [test comparison](../../results/five_ideas_confirmation_predictions.csv) shows five changed predictions. Four passengers have a recorded cabin. One has a missing cabin, since adding inputs can also change coefficients on the original features. No test outcomes were used.
