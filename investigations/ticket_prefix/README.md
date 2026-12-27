# Does a ticket prefix help predict survival?

Keep the proposed v8 candidate. The presence of a prefix hardly separates survivors from other passengers. Individual codes show large raw differences, but much of that variation is predictable from the other inputs. Adding the normalized code changed just two of 418 test predictions. Both affected passengers, 1179 and 1251, have numeric tickets. Refitting the model can shift other coefficients even for unrelated categories.

## Coverage and raw association

Remove the final serial number, uppercase the remaining text and strip punctuation and whitespace. This preserves the distinction between A/4 and A/5 while treating W./C. and W/C as WC. Across the manifest, 348 passengers have 223 distinct prefixed tickets with 34 normalized prefixes. Another 957 passengers hold 705 numeric tickets. Four rows have LINE without a serial number and are treated separately.

| Type | Labeled | Survived | Rate | Test |
| --- | ---: | ---: | ---: | ---: |
| Numeric | 661 | 254 | 38.43% | 296 |
| Prefixed | 226 | 87 | 38.50% | 122 |
| LINE | 4 | 1 | 25.00% | 0 |

## How much do other features explain?

The expected rate is the mean held-out probability from the logistic branch of v8, before blending and consensus. It accounts for class, sex, age, fare, title, family group, cabin, party composition and embarkation features. Each passenger's probability is averaged over ten grouped repetitions. The model has no ticket prefix input. This comparison describes residual patterns and does not identify a causal effect.

| Prefix | Labeled passengers | Distinct labeled tickets | Actual | Expected | Test passengers |
| --- | ---: | ---: | ---: | ---: | ---: |
| PC | 60 | 39 | 65.00% | 67.45% | 32 |
| CA | 41 | 22 | 34.15% | 32.51% | 27 |
| A5 | 21 | 20 | 9.52% | 12.60% | 7 |
| STONO2 | 18 | 17 | 44.44% | 20.08% | 3 |
| SOTONOQ | 15 | 15 | 13.33% | 14.23% | 9 |
| SCPARIS | 11 | 8 | 45.45% | 45.39% | 8 |
| WC | 10 | 6 | 10.00% | 25.63% | 5 |

Every labeled PC passenger was in first class. Only two of 21 A5 passengers were female. STONO2 and WC have larger residuals, but each covers few test rows. Many categories were inspected, and passengers sharing tickets may have dependent outcomes. These observations do not justify special rules.

## Incremental value on v8

Each variant adds one categorical feature to the proposed v8 logistic branch. Its hybrid partner and consensus rule stay fixed. The flag distinguishes numeric, prefixed and LINE. The full variant gives each normalized prefix its own category. The pooled version merges levels with fewer than ten passengers in each training fold. Unknown one-hot categories are ignored.

| Variant | Ordinary accuracy | Grouped accuracy | Test changes |
| --- | ---: | ---: | ---: |
| Proposed v8 | 84.98% | 83.37% | 0 |
| Flag | 84.97% | 83.26% | 1 |
| Full normalized prefix | 85.03% | 83.45% | 2 |
| Pooled prefix | 84.94% | 83.34% | 1 |

The full prefix gained 0.045 and 0.079 percentage points respectively, less than one additional correct classification per 891 passengers on average. It won six of ten seeds under both methods. All configurations reuse the v8 confirmation splits, so these small differences are exploratory.

## Reproduce

Run `.venv/bin/python -B -m investigations.ticket_prefix.run` from the project root. The [script](run.py) verifies the proposed v8 predictions and all 100 matched five-fold scores from seeds 97–106. The [type totals](../../results/ticket_prefix_by_type.csv), [prefix breakdown](../../results/ticket_prefix_by_prefix.csv), [scores](../../results/ticket_prefix_folds.csv), [summary](../../results/ticket_prefix_summary.csv) and [prediction comparison](../../results/ticket_prefix_predictions.csv) use only the provided manifest and training outcomes. Accuracy is averaged over equally weighted folds. Blank rates indicate categories without labeled passengers.
