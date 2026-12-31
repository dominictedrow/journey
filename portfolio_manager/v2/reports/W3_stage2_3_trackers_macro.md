# Wave 3 Stage 2 & 3 Trackers + Macro Lane Report (`P2..P5`, `X3`, `X4`)

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Tracker/MAE Device:** `cuda:0` | **X4 Device:** `cpu` | **Elapsed:** `8028.232s`

## Keep / Fallback Decisions

| Model | Baseline | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| `P2` | `p2_catboost_tracker` | `rmse` | `7/8` | `True` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P2` |
| `P3` | `p3_catboost_tracker` | `rmse` | `7/7` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P3` |
| `P4` | `p4_catboost_tracker` | `rmse` | `3/7` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P4` |
| `P5` | `p5_catboost_tracker` | `rmse` | `8/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P5` |
| `X3` | `unsupervised_mae_indpro_anchored` | `final_masked_mse` | `8/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\X3` |
| `X4` | `x4_trailing_4q_gdp_mean` | `rmse` | `2/7` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\X4` |

## P4 MoE Expert Utilization

- **Final Checkpoint Expert Usage:** `{"total_tokens": 614112, "n_experts": 6, "mean_gate_prob": [0.17148731257174188, 0.1723979798412175, 0.16029511148878073, 0.16519662692199874, 0.16569007512173542, 0.16493289411420903], "top1_fraction": [0.16950491115627117, 0.16950491115627117, 0.16595507008493565, 0.16713237976134646, 0.16451884998176228, 0.16338387785941327], "per_commodity_gate_prob": {"XAUUSD": [0.1692943568859907, 0.17636668640691514, 0.1570330669399825, 0.16811332108828678, 0.16633454521360044, 0.1628580234783], "XAGUSD": [0.15719993938123394, 0.16821901469873735, 0.15556043857510102, 0.1565655365577946, 0.19510366442868518, 0.16735140640089574], "USOIL": [0.1844511972424732, 0.17673161441806895, 0.16271489027472513, 0.17965495155533004, 0.1376925840538657, 0.15875476277830425], "COPPER": [0.16663534576572653, 0.17098638910124475, 0.1597030213444938, 0.15910951898331574, 0.17572253205853794, 0.16784319278897436], "COFFEE": [0.17064052541808009, 0.1688175767111313, 0.16030599809347196, 0.15709328295716357, 0.17459804415407276, 0.16854457266232234], "SUGAR": [0.18070251073694674, 0.17326659771120745, 0.16645325370490996, 0.17064315039010164, 0.1446890808216504, 0.16424540657645748]}, "per_commodity_top1_fraction": {"XAUUSD": [0.16069055807409724, 0.18173557917773955, 0.1513990933249961, 0.1822045490073472, 0.17312802876348288, 0.15084219165233703], "XAGUSD": [0.11939190245427544, 0.1530404877286228, 0.15858019384086292, 0.11269931217758324, 0.3056413162419884, 0.1506467875566672], "USOIL": [0.21459277786462405, 0.17319642019696732, 0.1659176176332656, 0.244958574331718, 0.04876309207440988, 0.15257151789901516], "COPPER": [0.15571752383929968, 0.17303032671564797, 0.16711935282163515, 0.1338420353290605, 0.19625410348600908, 0.17403665780834765], "COFFEE": [0.167910739409098, 0.16218539940597154, 0.1689366109113647, 0.1304517742691887, 0.19146670314209785, 0.1790487728622792], "SUGAR": [0.1987259652962326, 0.1738412537126778, 0.18377755197748946, 0.19863803345318118, 0.07185985618258559, 0.17315733937783337]}, "normalized_entropy": 0.9998279471222677, "effective_experts": 5.998150620838213, "max_expert_share": 0.1723979798412175, "is_collapsed": false, "collapse_threshold": 0.75}`

## X3 Global Health Direction Anchoring (`world_industrial_production`)

- **Sign Multiplier:** `-1` | **Train Ref Corr:** `0.5271261106454687` | **PC1 Explained Var Ratio:** `0.2669261001272502`
