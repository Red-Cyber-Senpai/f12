# Walmart Store Sales Profiling Report

## 1. Overview & Series Coverage
- **Rows (`train.csv`)**: 421,570
- **Date span**: `2010-02-05` to `2012-10-26` (143 unique Fridays, `W-FRI`)
- **Stores / Depts**: 45 stores × 81 depts (Cartesian grid = 3,645)
- **Observed `(Store, Dept)` series**: 3,331 (314 absent/intermittent)
- **Series length (weeks)**: min=1, median=143.0, max=143
- **Context >= 52 weeks**: 2,991 series (`< 52` weeks: 340 series)

## 2. Negative Sales (Returns)
- **Negative `Weekly_Sales` rows**: 1,285 (0.305%), min=-4,988.94, affected series=376
- **Handling**: Clip to `0.0` (matching Favorita).

## 3. MarkDown1..5 Availability
| Column | First Non-Null | Overall Missing | Post-Launch Missing |
|---|---|---|---|
| `MarkDown1` | 2011-11-11 | 50.8% | 0.4% |
| `MarkDown2` | 2011-11-11 | 64.3% | 27.9% |
| `MarkDown3` | 2011-11-11 | 55.9% | 10.8% |
| `MarkDown4` | 2011-11-11 | 57.7% | 14.5% |
| `MarkDown5` | 2011-11-11 | 50.5% | 0.0% |

## 4. Exogenous Signals (Leakage Prevention)
| Column | Missingness | Role |
|---|---|---|
| `Temperature` | 0.00% | `past_observed` (prevents competition leakage) |
| `Fuel_Price` | 0.00% | `past_observed` (prevents competition leakage) |
| `CPI` | 7.14% | `past_observed` (prevents competition leakage) |
| `Unemployment` | 7.14% | `past_observed` (prevents competition leakage) |

## 5. Holiday Weeks (5x WMAE Weight)
- **Holiday dates (10)**: 2010-02-12, 2010-09-10, 2010-11-26, 2010-12-31, 2011-02-11, 2011-09-09, 2011-11-25, 2011-12-30, 2012-02-10, 2012-09-07
- **Holiday volume share**: 7.50%

## 6. Store Metadata
- **Store Types**: {'A': 22, 'B': 17, 'C': 6}
- **Store Size**: min=34,875, median=126,512, max=219,622

## 7. `DatasetSpec` Verification (`get_spec('walmart')`)
- `freq`: `W-FRI`, `horizon`: `13`, `season_length`: `52`
- `holdout_cutoff`: `2012-07-27` (final 13 weeks through `2012-10-26`)
