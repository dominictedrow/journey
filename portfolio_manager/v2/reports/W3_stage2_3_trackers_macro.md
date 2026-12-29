# Wave 3 Stage 2 & 3 Trackers + Macro Lane Report (`P2..P5`, `X3`, `X4`)

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Tracker/MAE Device:** `cuda:0` | **X4 Device:** `cpu` | **Elapsed:** `11727.524s`

## Keep / Fallback Decisions

| Model | Baseline | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| `P2` | `p2_catboost_tracker` | `rmse` | `1/8` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P2` |
| `P3` | `p3_catboost_tracker` | `rmse` | `2/7` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P3` |
| `P4` | `p4_catboost_tracker` | `rmse` | `2/7` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P4` |
| `P5` | `p5_catboost_tracker` | `rmse` | `1/8` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P5` |
| `X3` | `unsupervised_mae_indpro_anchored` | `final_masked_mse` | `8/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\X3` |
| `X4` | `x4_trailing_4q_gdp_mean` | `rmse` | `0/7` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\X4` |

## P4 MoE Expert Utilization

- **Final Checkpoint Expert Usage:** `{"total_tokens": 1872480, "n_experts": 6, "mean_gate_prob": [0.18659070934103156, 0.19367839435790313, 0.18569914526234718, 0.1434422062410634, 0.1694138323200147, 0.12117571247106178], "top1_fraction": [0.1749877168247458, 0.18161262069554815, 0.17401040331538922, 0.16659991027941554, 0.15229001110826285, 0.15049933777663846], "per_commodity_gate_prob": {"XAUUSD": [0.1796423254682919, 0.20677663063212906, 0.14175809632647893, 0.18996311514819283, 0.19059542201431834, 0.09126441046100191], "XAGUSD": [0.17601661969878277, 0.18133440949038288, 0.18211788609203727, 0.2016267890764288, 0.18295790344577478, 0.07594639220946887], "USOIL": [0.18355332656563073, 0.16512693968437153, 0.1964423196489378, 0.0748140025232214, 0.153242179242806, 0.22682123229579518], "COPPER": [0.17506998272962176, 0.18257290661658246, 0.18510093741750136, 0.18068777024258167, 0.17047005075450092, 0.1060983523031158], "COFFEE": [0.2037803597931154, 0.23946148485250407, 0.18526811875210503, 0.1375873614947747, 0.1656239750345878, 0.06827870003429586], "SUGAR": [0.20148164179074687, 0.18679799487144882, 0.2235075133370228, 0.07597419896118103, 0.1535934634281004, 0.15864518752269272]}, "per_commodity_top1_fraction": {"XAUUSD": [0.13375096129197642, 0.229245706229172, 0.052162906946936684, 0.25789220712637784, 0.2251409894898744, 0.10180722891566266], "XAGUSD": [0.14813188925916432, 0.1358369648807998, 0.15489618046654705, 0.31096193283773393, 0.20821584209177135, 0.04195719046398359], "USOIL": [0.14705524224557806, 0.08593309407844142, 0.196167649320687, 0.024589848756729045, 0.09501730325557549, 0.451236862342989], "COPPER": [0.14850679312996667, 0.1489265572930018, 0.18290182004614203, 0.2475999743655473, 0.1743687516021533, 0.09769610356318893], "COFFEE": [0.22391374006664957, 0.35716162522430145, 0.14503332478851577, 0.12523391438092796, 0.10981479107921045, 0.038842604460394774], "SUGAR": [0.2485676749551397, 0.13257177646757243, 0.3129005383235068, 0.033321584209177135, 0.10118238913099205, 0.1714560369136119]}, "normalized_entropy": 0.9928225558571004, "effective_experts": 5.923332517226646, "max_expert_share": 0.19367839435790313, "is_collapsed": false, "collapse_threshold": 0.75}`

## X3 Global Health Direction Anchoring (`world_industrial_production`)

- **Sign Multiplier:** `-1` | **Train Ref Corr:** `0.5271261106454687` | **PC1 Explained Var Ratio:** `0.2669261001272502`
