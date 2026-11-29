# Task 8 data dictionary

All amounts are USD billions unless explicitly specified. Rates are fractions, not percentages; IDs are zero-based. One row of `main_run/main_dataset.csv` is one retained allocation and its clearing result. The banking system is the unit of grouping for Task 9, not the individual row. The 21,000 rows are correlated within systems and paths; do not treat them as independent banking systems. Use the previously approved grouped cross-validation design.

## Master CSV

| Field(s) | Meaning |
|---|---|
| stage, root_seed | `main` and recorded independent root seed |
| case_id | Unique case ID, also stored in allocation NPZ |
| system_id | Banking system ID (0–99), grouping variable |
| topology, topology_id | random (0), core_periphery (1) |
| start_id | Independently generated initial allocation (0–4) |
| direction | initial, increase, decrease; initial recorded only once |
| successful_transfers | Cumulative accepted transfers within branch, 0 or 2,000–20,000 in steps of 2,000 |
| proposals, rejected_proposals | Cumulative attempts and rejections within branch; do not sum across checkpoints |
| bank_hash, topology_hash, allocation_hash | SHA-256 fingerprints of matched banking inputs, fixed CDS support, and notionals on that support |
| bank_network_attempts, cds_topology_attempts | Number of attempts under pre-approved feasibility rules |
| loan_edges, cds_edges, cds_contracts | Counts of active loan edges, CDS seller–buyer edges, and seller–buyer–reference triples |
| total_cds_notional_bn | Sum of gross covered pre-shock CDS notional |
| dominant_seller_id, dominant_seller_core | Largest gross selling bank index; 1 if large/core bank, otherwise 0 |
| hhi | Sum of squared seller shares, including all 100 banks |
| gini | Sum of pairwise absolute seller-share differences divided by 200, including zero sellers |
| primary_defaults | Number of shock-only defaults (frozen within system) |
| final_defaults | Number of defaults after simultaneous clearing |
| contagious_defaults | Final defaults excluding primary defaults |
| initially_solvent_banks | 100 minus primary defaults |
| initially_solvent_deposits_bn | Sum of pre-clearing deposits among initially solvent banks |
| contagious_default_rate | Contagious defaults / initially solvent banks (primary outcome) |
| unpaid_deposits_bn | Sum of D_i*(1-r_i) over initially solvent banks (secondary outcome, absolute) |
| normalised_unpaid_deposits | Unpaid deposits divided by initially solvent deposits |
| iterations | Solver iterations counted according to archived implementation (initial vector is iteration 0) |
| fixed_point_residual | Maximum absolute recovery-vector map residual |
| fallback | 1 if higher precision default-boundary handling was required, otherwise 0 |
| coverage_relative_error | Maximum loan-relative coverage discrepancy |
| covered_identity_bn | Maximum absolute covered-asset identity residual across banks |
| payment_residual_bn | Maximum absolute payment-balance residual across banks |
| conservation_bn | Absolute system-wide financial conservation discrepancy |
| tight_reference_difference, dense_recovery_difference | Intentionally blank in main mode (pilot-only comparisons) |

## Systems: `main_run/systems/III.npz`

Each file stores one immutable system for both topologies and 210 allocations. `profiles` is 100 x 8, with `columns` naming assets, safe assets, corporate assets, mortgages, interbank assets, CAR, equity and deposits. CAR is a fraction. `W` is 100 x 100 lender-by-borrower interbank loan exposures. `external_assets` are post-shock non-interbank assets; `shock_loss` is the credit-shock loss vector; `primary` is the frozen boolean primary-default vector; `core` identifies large/core banks; `network_attempts` is the loan-generation attempt count.

## Allocations: `main_run/allocations/III_KIND.npz`

One file per system and topology, 105 cases per file. `H` is the boolean 100 x 100 CDS seller-to-buyer adjacency matrix; `s`, `b`, `k` are aligned arrays of seller, protection buyer and reference borrower IDs; all three distinct. `case_id` aligns with the CSV. `notionals` has shape (105, number_of_contracts) and holds strictly positive notionals on fixed triple support. `recovery`, `final_defaults`, `seller_totals` each have shape (105,100), storing final recovery rates, boolean final default labels and pre-clearing gross selling totals. Primary mask and deposits are in the corresponding system file. Derived data can be reconstructed by joining the case IDs and system IDs. Load using NumPy's `np.load` (no pickle required).

## Validation and provenance

`config.json` records exact RNG root and component spawn-key convention, parameters, environment versions and source hashes; `validation.json` records runtime, checks, counts and SHA-256 file hashes. `persisted_verification.json` independently rechecks all saved cases and checksums. `seed_separation.json` records historical banking-profile separation checks. `source_provenance.json` records unchanged source files from Task 7.6. No association analysis is included.
