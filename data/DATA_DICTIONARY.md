# Raw Synthetic Dataset Data Dictionary

`environmental.db` and `synthetic/environmental_synthetic.csv` contain the same unprocessed observations.

| Field | Type | Unit | Valid range / missing meaning |
|---|---|---|---|
| `observation_id` | integer | — | Unique SQLite primary key; metadata. |
| `timestamp` | real | simulated seconds | Non-negative simulated ordering value; metadata, not a sequence guarantee. |
| `person_present` | integer | boolean | `0` absent; `1` present. |
| `distance` | real | metres | 0.5–6.0 if present; `NULL` when absent/unavailable. |
| `movement_intensity` | real | normalized | 0.0–1.0; zero when absent. |
| `body_orientation` | real | degrees | 0–360 if present; `NULL` when absent/unavailable. |
| `body_height` | real | metres | 0.8–2.0 if present; `NULL` when absent/unavailable. |
| `speaking` | integer | boolean | `0` or `1`; zero when absent. |
| `activity_label` | integer | — | Target: 0 absent, 1 standing, 2 sitting, 3 walking. |

The potential inputs are presence and physical/sensor fields. `activity_label` is the target. `observation_id` and `timestamp` are metadata.

## Assumptions and limitations

Default generation produces 250 independent rows per class. Standing and sitting movement ranges from 0–0.20; walking uses 0.15–1.0. Sitting height is 0.8–1.5; standing/walking is 1.3–2.0. Distance, orientation, and speaking follow the documented generator rules. These synthetic distributions are illustrative assumptions rather than measurements of people.

Rows are independent observations, not continuous motion. The dataset omits real sensor noise, environments, people, occlusion, multiple-person cases, and acoustic context. It can therefore encode strong artificial bias. In particular, `person_present` makes class 0 relatively easy to identify and should be examined in future evaluation. Synthetic performance does not demonstrate real-world performance.
