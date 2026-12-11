# Part C — head information audit

Correction: previous width experiments enlarged only the G/phi hidden heads. Item, pool, condition_item and condition_pool stayed width64; overall/trunk capacity was not tested. SiLU is rejected for the new runs. No production change.

## Exact input path

Each product supplies32 normalized primitive/menu descriptors;3 current-stock features(stock/capacity, bounded cover, log1p cover);3 price-regime indicators; relative money scale;48 menu-embedding summaries; and5 independent-policy/menu summaries. These92 coordinates pass through item92→64→64(tanh).
Each feasible menu action has5 tokens(quantity/capacity, post-consumption stock/capacity, asinh relative immediate cost/sigma, asinh relative independent Q/sigma, shortage/usage), embedded5→16→16(tanh). Mean/min/max over feasible actions give the48 menu coordinates; all listings and tiers remain in the cash tensors.
Across ALL products, item embeddings are pooled by coordinatewise MEAN, MIN and MAX:3×64=192 coordinates. Add10 globals: log1p(K/sigma), log(sigma/mean product money), log1p(product count), bounded earliest CURRENT cover,3 probabilities in the current price-transition row, and3 price-regime indicators. This is the202-feature pool input; pool202→64→64(tanh).
A second route embeds each product’s32 descriptors plus3 exact independent-policy features(reorder probability, log1p expected time through next reorder, log1p current cover):35→64→64(tanh). Mean/min/max across products feed condition_pool192→64(linear). That residual is ADDED to the first pooled64-vector; the combined latent is not bounded by tanh.
G takes that64-vector plus4 features of the candidate earliest POST-ORDER runout m: log1p(m),m/(1+m),sin(2pi m),cos(2pi m). G has NO direct per-product stock/context/condition input outside the pooled summary. Its raw output is anchored by subtracting the same head at m=0 and multiplied by(K/sigma)/(1+K/sigma).
Phi takes the same64-vector, its OWN32 descriptors,4 own POST-ORDER cover features and4 earliest-runout features(104 coordinates). Its OWN3 exact conditions pass through a separate3→64 linear route added before its first tanh. Other products reach phi through the pooled64-vector; other candidate covers enter directly only through the earliest runout. Price regime is in the pooled route and affects exact conditions/local menu summaries.

## Ratio definition and limitations

Euclidean distance after fixed physical clamping/scaling. No data-statistic standardization. Phi includes its separate3-dimensional exact-condition input.
For each state and product (phi), nearest other state sharing at least one feasible query: same m for G, same(m,h_j) for phi. Product index matched. Self excluded.
RMS target difference over shared queries; RMS with arithmetic mean endpoint exact query probabilities, normalized on shared support. Shared endpoint masses are reported.
G canonicalization absorbs per-product phi means and anchors at maximum runout; phi is centered over feasible own-cover categories. These operations depend on supports, not just a single head query.
Free projection potentials need not be uniquely identified by basket probabilities even after this gauge convention. High coordinate steepness alone is not proof of missing economic information.
Native network deltas before canonicalization and gate-augmented input distances are controls. The known K/sigma gate is outside the hidden head input.
The exact-condition cycle feature is expected time through the next reorder from the current state, not a steady-state average cycle length.

## Distributions

| Head | Quantity | Median | P90 | P99 | Max |
|:---|:---|---:|---:|---:|---:|
| G | target_plain_ratio | 1.248703 | 7.70853 | 22.4909 | 22.4909 |
| G | target_exact_weighted_ratio | 0.9350598 | 5.570118 | 22.4909 | 22.4909 |
| G | network_plain_ratio | 0.8400792 | 5.614159 | 17.33106 | 25.66175 |
| G | network_exact_weighted_ratio | 0.6926169 | 3.032186 | 17.25194 | 25.66175 |
| G | native_network_plain_ratio | 0.07851802 | 0.2883551 | 0.3281866 | 0.3361723 |
| G | native_network_exact_weighted_ratio | 0.08167362 | 0.2815893 | 0.3797081 | 0.4754195 |
| G | target_over_network_plain | 0.9145139 | 5.277009 | 7.995693 | 8.980373 |
| G | target_over_network_exact_weighted | 0.9852276 | 5.774458 | 7.995693 | 8.980373 |
| phi | target_plain_ratio | 0.04863201 | 0.9579576 | 5.395573 | 8.64968 |
| phi | target_exact_weighted_ratio | 0.04248682 | 0.7185254 | 5.395573 | 8.64968 |
| phi | network_plain_ratio | 0.05006148 | 0.6367262 | 1.691355 | 8.344841 |
| phi | network_exact_weighted_ratio | 0.03016138 | 0.6082874 | 1.399536 | 8.344841 |
| phi | native_network_plain_ratio | 1.691414 | 7.462009 | 14.15758 | 15.74364 |
| phi | native_network_exact_weighted_ratio | 1.561307 | 7.511847 | 13.53143 | 15.12516 |
| phi | target_over_network_plain | 0.5452852 | 6.496601 | 391.8632 | 758.4377 |
| phi | target_over_network_exact_weighted | 0.6787353 | 8.854095 | 391.8632 | 758.4377 |

## Phi by product

| Product | Quantity | Median | P90 | P99 | Max |
|---:|:---|---:|---:|---:|---:|
| 0 | target_plain_ratio | 0.06087515 | 0.9579576 | 4.866387 | 8.64968 |
| 0 | target_exact_weighted_ratio | 0.06831465 | 0.3630835 | 4.734394 | 8.64968 |
| 0 | network_plain_ratio | 0.02042578 | 0.5328318 | 5.243439 | 8.344841 |
| 0 | network_exact_weighted_ratio | 0.01723866 | 0.7164632 | 3.997783 | 8.344841 |
| 0 | native_network_plain_ratio | 2.223044 | 7.365249 | 9.563937 | 10.4183 |
| 0 | native_network_exact_weighted_ratio | 2.223044 | 6.726444 | 9.563937 | 10.4183 |
| 0 | target_over_network_plain | 1.004954 | 6.897634 | 166.7912 | 341.8757 |
| 0 | target_over_network_exact_weighted | 0.9686295 | 6.897634 | 166.7912 | 341.8757 |
| 1 | target_plain_ratio | 0.0739929 | 0.8820871 | 2.227389 | 2.227389 |
| 1 | target_exact_weighted_ratio | 0.05964748 | 0.8128691 | 2.471464 | 2.853223 |
| 1 | network_plain_ratio | 0.04802779 | 0.6502542 | 1.422082 | 1.422082 |
| 1 | network_exact_weighted_ratio | 0.04059365 | 0.7057706 | 0.818856 | 0.8265058 |
| 1 | native_network_plain_ratio | 1.319267 | 7.375706 | 11.92479 | 14.02403 |
| 1 | native_network_exact_weighted_ratio | 1.289877 | 7.511847 | 11.32504 | 13.31444 |
| 1 | target_over_network_plain | 0.6795377 | 10.05894 | 758.4377 | 758.4377 |
| 1 | target_over_network_exact_weighted | 0.9929025 | 13.26956 | 758.4377 | 758.4377 |
| 2 | target_plain_ratio | 0.03348126 | 0.5019681 | 5.395573 | 5.395573 |
| 2 | target_exact_weighted_ratio | 0.02624908 | 0.4698918 | 5.395573 | 5.395573 |
| 2 | network_plain_ratio | 0.06874037 | 0.5970184 | 1.395789 | 1.45536 |
| 2 | network_exact_weighted_ratio | 0.06224594 | 0.3571548 | 1.372233 | 1.393371 |
| 2 | native_network_plain_ratio | 1.614343 | 7.482288 | 15.3675 | 15.74364 |
| 2 | native_network_exact_weighted_ratio | 1.423176 | 7.527443 | 15.12365 | 15.12516 |
| 2 | target_over_network_plain | 0.1335748 | 5.005595 | 9.427156 | 10.36215 |
| 2 | target_over_network_exact_weighted | 0.37914 | 4.344257 | 9.427156 | 10.36215 |

## G five steepest plain pairs

State26 vs54, productNone, distance2.85928, target ratio22.4909, network ratio3.032186.
```json
{
  "stock": {
    "a": [
      0.0,
      2.0,
      0.0
    ],
    "b": [
      0.0,
      2.0,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      4.0,
      0.0
    ],
    "b": [
      0.0,
      2.0,
      1.0
    ]
  },
  "usage": {
    "a": [
      1.5,
      0.5,
      0.5
    ],
    "b": [
      1.0,
      1.0,
      1.5
    ]
  },
  "capacity": {
    "a": [
      3.0,
      2.0,
      2.0
    ],
    "b": [
      4.0,
      2.0,
      3.0
    ]
  },
  "sigma": {
    "a": 0.1961028277873993,
    "b": 0.11864087730646133
  },
  "K_over_sigma": {
    "a": 7.649048292287723,
    "b": 12.643197134536935
  },
  "product_money": {
    "a": [
      0.9710822105407715,
      0.9024373888969421,
      1.0588990449905396
    ],
    "b": [
      0.8031894564628601,
      1.0560274124145508,
      1.0356354713439941
    ]
  },
  "line_cost_context": {
    "a": [
      0.041389741003513336,
      0.5568145513534546,
      0.8225541114807129
    ],
    "b": [
      0.5656718015670776,
      0.9947556853294373,
      0.6801257729530334
    ]
  },
  "holding_rate": {
    "a": [
      0.08169639110565186,
      0.13256433606147766,
      0.1039961725473404
    ],
    "b": [
      0.14435088634490967,
      0.10276773571968079,
      0.08557227998971939
    ]
  },
  "shortage_cost_context": {
    "a": [
      26.787431716918945,
      20.3743839263916,
      24.944231033325195
    ],
    "b": [
      7.37809944152832,
      9.151352882385254,
      7.953845024108887
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 2
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.872801661491394,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8522014021873474,
        0.8285223841667175
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.2714964151382446,
        0.763250470161438
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        1.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ]
    ],
    "b": [
      [
        0.725670337677002,
        0.13716483116149902,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.725670337677002,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.13716483116149902,
        0.725670337677002
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "all_units",
      "flat",
      "incremental"
    ],
    "b": [
      "incremental",
      "flat",
      "flat"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      4
    ],
    "b_shape": [
      3,
      3,
      5
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 19.409332275390625
  }
}
```

State55 vs8, productNone, distance4.598235, target ratio19.27776, network ratio25.66175.
```json
{
  "stock": {
    "a": [
      2.0,
      3.0,
      0.0
    ],
    "b": [
      3.0,
      0.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      1.3333333333333333,
      1.5,
      0.0
    ],
    "b": [
      3.0,
      0.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.5,
      2.0,
      1.0
    ],
    "b": [
      1.0,
      0.5,
      0.5
    ]
  },
  "capacity": {
    "a": [
      3.0,
      4.0,
      4.0
    ],
    "b": [
      4.0,
      2.0,
      2.0
    ]
  },
  "sigma": {
    "a": 0.20007601380348206,
    "b": 0.0548969991505146
  },
  "K_over_sigma": {
    "a": 12.495250942252083,
    "b": 45.539829839252064
  },
  "product_money": {
    "a": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ],
    "b": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ]
  },
  "line_cost_context": {
    "a": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ],
    "b": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ]
  },
  "holding_rate": {
    "a": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ],
    "b": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ]
  },
  "shortage_cost_context": {
    "a": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ],
    "b": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ]
  },
  "price_regime": {
    "a": 0,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ],
    "b": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "case",
      "flat",
      "pack"
    ],
    "b": [
      "flat",
      "flat",
      "case"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      11
    ],
    "b_shape": [
      3,
      3,
      5
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```

State8 vs33, productNone, distance4.126294, target ratio15.15114, network ratio12.43844.
```json
{
  "stock": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      0.0,
      1.0,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      0.0,
      1.0,
      3.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.0,
      1.0,
      0.5
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      2.0,
      2.0,
      2.0
    ]
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.06298434734344482
  },
  "K_over_sigma": {
    "a": 45.539829839252064,
    "b": 39.69240145282208
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      0.9975316524505615,
      1.0850170850753784,
      0.8566762208938599
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.6815263628959656,
      0.24212951958179474,
      0.17875027656555176
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.08909142762422562,
      0.1803893744945526,
      0.041228171437978745
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      9.747480392456055,
      5.209068298339844,
      5.361246109008789
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.9117726683616638,
        1.2268571853637695
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8275458216667175,
        0.987807035446167
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ],
      [
        1.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.7166999578475952,
        0.1416500210762024,
        0.1416500210762024
      ],
      [
        0.1416500210762024,
        0.7166999578475952,
        0.1416500210762024
      ],
      [
        0.1416500210762024,
        0.1416500210762024,
        0.7166999578475952
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "flat",
      "pack",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        1.0,
        2.0,
        0.5,
        1.5,
        1.0,
        2.0,
        1.5,
        2.0
      ],
      [
        0.0,
        2.0,
        1.0,
        2.0,
        0.5,
        1.5,
        1.0,
        2.0,
        1.5,
        2.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      10
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.544353485107422
  }
}
```

State20 vs26, productNone, distance2.993013, target ratio14.9453, network ratio1.664218.
```json
{
  "stock": {
    "a": [
      0.5,
      0.0,
      0.0
    ],
    "b": [
      0.0,
      2.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      1.0,
      0.0,
      0.0
    ],
    "b": [
      0.0,
      4.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      0.5,
      2.0,
      1.0
    ],
    "b": [
      1.5,
      0.5,
      0.5
    ]
  },
  "capacity": {
    "a": [
      3.0,
      4.0,
      2.0
    ],
    "b": [
      3.0,
      2.0,
      2.0
    ]
  },
  "shared_K": {
    "a": 2.0,
    "b": 1.5
  },
  "sigma": {
    "a": 0.2372901290655136,
    "b": 0.1961028277873993
  },
  "K_over_sigma": {
    "a": 8.428500620216775,
    "b": 7.649048292287723
  },
  "product_money": {
    "a": [
      1.108122706413269,
      1.1915260553359985,
      1.0386830568313599
    ],
    "b": [
      0.9710822105407715,
      0.9024373888969421,
      1.0588990449905396
    ]
  },
  "line_cost_context": {
    "a": [
      0.13132038712501526,
      0.7690423130989075,
      0.30161064863204956
    ],
    "b": [
      0.041389741003513336,
      0.5568145513534546,
      0.8225541114807129
    ]
  },
  "holding_rate": {
    "a": [
      0.16515924036502838,
      0.059526342898607254,
      0.09382815659046173
    ],
    "b": [
      0.08169639110565186,
      0.13256433606147766,
      0.1039961725473404
    ]
  },
  "shortage_cost_context": {
    "a": [
      25.811220169067383,
      29.10028839111328,
      16.057825088500977
    ],
    "b": [
      26.787431716918945,
      20.3743839263916,
      24.944231033325195
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        1.1048154830932617,
        0.7725504040718079
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.2504394054412842,
        0.7314809560775757
      ]
    ],
    "b": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.872801661491394,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.753307580947876,
        0.12334621697664261,
        0.12334621697664261
      ],
      [
        0.12334621697664261,
        0.753307580947876,
        0.12334621697664261
      ],
      [
        0.12334621697664261,
        0.12334621697664261,
        0.753307580947876
      ]
    ],
    "b": [
      [
        1.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "all_units",
      "all_units",
      "flat"
    ],
    "b": [
      "all_units",
      "flat",
      "incremental"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      4
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 8.886405944824219
  }
}
```

State13 vs26, productNone, distance3.121804, target ratio11.70868, network ratio7.250435.
```json
{
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.5,
      0.5,
      0.5
    ]
  },
  "shared_K": {
    "a": 3.5,
    "b": 1.5
  },
  "K_over_sigma": {
    "a": 17.847779348671352,
    "b": 7.649048292287723
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 0.5
  }
}
```


## G five steepest exact_weighted pairs

State26 vs54, productNone, distance2.85928, target ratio22.4909, network ratio3.032186.
```json
{
  "stock": {
    "a": [
      0.0,
      2.0,
      0.0
    ],
    "b": [
      0.0,
      2.0,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      4.0,
      0.0
    ],
    "b": [
      0.0,
      2.0,
      1.0
    ]
  },
  "usage": {
    "a": [
      1.5,
      0.5,
      0.5
    ],
    "b": [
      1.0,
      1.0,
      1.5
    ]
  },
  "capacity": {
    "a": [
      3.0,
      2.0,
      2.0
    ],
    "b": [
      4.0,
      2.0,
      3.0
    ]
  },
  "sigma": {
    "a": 0.1961028277873993,
    "b": 0.11864087730646133
  },
  "K_over_sigma": {
    "a": 7.649048292287723,
    "b": 12.643197134536935
  },
  "product_money": {
    "a": [
      0.9710822105407715,
      0.9024373888969421,
      1.0588990449905396
    ],
    "b": [
      0.8031894564628601,
      1.0560274124145508,
      1.0356354713439941
    ]
  },
  "line_cost_context": {
    "a": [
      0.041389741003513336,
      0.5568145513534546,
      0.8225541114807129
    ],
    "b": [
      0.5656718015670776,
      0.9947556853294373,
      0.6801257729530334
    ]
  },
  "holding_rate": {
    "a": [
      0.08169639110565186,
      0.13256433606147766,
      0.1039961725473404
    ],
    "b": [
      0.14435088634490967,
      0.10276773571968079,
      0.08557227998971939
    ]
  },
  "shortage_cost_context": {
    "a": [
      26.787431716918945,
      20.3743839263916,
      24.944231033325195
    ],
    "b": [
      7.37809944152832,
      9.151352882385254,
      7.953845024108887
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 2
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.872801661491394,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8522014021873474,
        0.8285223841667175
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.2714964151382446,
        0.763250470161438
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        1.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ]
    ],
    "b": [
      [
        0.725670337677002,
        0.13716483116149902,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.725670337677002,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.13716483116149902,
        0.725670337677002
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "all_units",
      "flat",
      "incremental"
    ],
    "b": [
      "incremental",
      "flat",
      "flat"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      4
    ],
    "b_shape": [
      3,
      3,
      5
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 19.409332275390625
  }
}
```

State55 vs8, productNone, distance4.598235, target ratio19.27776, network ratio25.66175.
```json
{
  "stock": {
    "a": [
      2.0,
      3.0,
      0.0
    ],
    "b": [
      3.0,
      0.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      1.3333333333333333,
      1.5,
      0.0
    ],
    "b": [
      3.0,
      0.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.5,
      2.0,
      1.0
    ],
    "b": [
      1.0,
      0.5,
      0.5
    ]
  },
  "capacity": {
    "a": [
      3.0,
      4.0,
      4.0
    ],
    "b": [
      4.0,
      2.0,
      2.0
    ]
  },
  "sigma": {
    "a": 0.20007601380348206,
    "b": 0.0548969991505146
  },
  "K_over_sigma": {
    "a": 12.495250942252083,
    "b": 45.539829839252064
  },
  "product_money": {
    "a": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ],
    "b": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ]
  },
  "line_cost_context": {
    "a": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ],
    "b": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ]
  },
  "holding_rate": {
    "a": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ],
    "b": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ]
  },
  "shortage_cost_context": {
    "a": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ],
    "b": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ]
  },
  "price_regime": {
    "a": 0,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ],
    "b": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "case",
      "flat",
      "pack"
    ],
    "b": [
      "flat",
      "flat",
      "case"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      11
    ],
    "b_shape": [
      3,
      3,
      5
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```

State8 vs33, productNone, distance4.126294, target ratio12.64909, network ratio12.31284.
```json
{
  "stock": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      0.0,
      1.0,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      0.0,
      1.0,
      3.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.0,
      1.0,
      0.5
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      2.0,
      2.0,
      2.0
    ]
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.06298434734344482
  },
  "K_over_sigma": {
    "a": 45.539829839252064,
    "b": 39.69240145282208
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      0.9975316524505615,
      1.0850170850753784,
      0.8566762208938599
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.6815263628959656,
      0.24212951958179474,
      0.17875027656555176
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.08909142762422562,
      0.1803893744945526,
      0.041228171437978745
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      9.747480392456055,
      5.209068298339844,
      5.361246109008789
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.9117726683616638,
        1.2268571853637695
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8275458216667175,
        0.987807035446167
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ],
      [
        1.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.7166999578475952,
        0.1416500210762024,
        0.1416500210762024
      ],
      [
        0.1416500210762024,
        0.7166999578475952,
        0.1416500210762024
      ],
      [
        0.1416500210762024,
        0.1416500210762024,
        0.7166999578475952
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "flat",
      "pack",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        1.0,
        2.0,
        0.5,
        1.5,
        1.0,
        2.0,
        1.5,
        2.0
      ],
      [
        0.0,
        2.0,
        1.0,
        2.0,
        0.5,
        1.5,
        1.0,
        2.0,
        1.5,
        2.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      10
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.544353485107422
  }
}
```

State5 vs49, productNone, distance4.706783, target ratio8.009641, network ratio1.176298.
```json
{
  "stock": {
    "a": [
      0.0,
      0.0,
      1.5
    ],
    "b": [
      2.0,
      1.5,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      0.0,
      1.0
    ],
    "b": [
      2.0,
      1.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      0.5,
      0.5,
      1.5
    ],
    "b": [
      1.0,
      1.5,
      2.0
    ]
  },
  "capacity": {
    "a": [
      2.0,
      2.0,
      3.0
    ],
    "b": [
      2.0,
      3.0,
      4.0
    ]
  },
  "sigma": {
    "a": 0.18083712458610535,
    "b": 0.1707969456911087
  },
  "K_over_sigma": {
    "a": 11.05967596298349,
    "b": 11.709811272720643
  },
  "product_money": {
    "a": [
      1.167167067527771,
      0.9989973306655884,
      1.1835588216781616
    ],
    "b": [
      0.8415716290473938,
      1.0210514068603516,
      1.0628284215927124
    ]
  },
  "line_cost_context": {
    "a": [
      0.27805882692337036,
      0.4221378564834595,
      0.1008775532245636
    ],
    "b": [
      0.8163403868675232,
      0.6883087158203125,
      0.7150557637214661
    ]
  },
  "holding_rate": {
    "a": [
      0.030068647116422653,
      0.12800514698028564,
      0.02128257416188717
    ],
    "b": [
      0.07329513132572174,
      0.02288467437028885,
      0.19127392768859863
    ]
  },
  "shortage_cost_context": {
    "a": [
      28.31630516052246,
      19.87741470336914,
      27.403060913085938
    ],
    "b": [
      11.294829368591309,
      7.50503396987915,
      23.92104148864746
    ]
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7686300277709961,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.7471983432769775,
        1.2171036005020142
      ]
    ],
    "b": [
      [
        1.0,
        0.9568710327148438,
        1.0502591133117676
      ],
      [
        1.0,
        1.1327999830245972,
        1.259417176246643
      ],
      [
        1.0,
        1.0097006559371948,
        0.916174054145813
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ],
      [
        1.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.8035717010498047,
        0.09821416437625885,
        0.09821416437625885
      ],
      [
        0.09821416437625885,
        0.8035717010498047,
        0.09821416437625885
      ],
      [
        0.09821416437625885,
        0.09821416437625885,
        0.8035717010498047
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "case",
      "case"
    ],
    "b": [
      "pack",
      "case",
      "all_units"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0
      ],
      [
        0.0,
        2.0,
        0.0
      ],
      [
        0.0,
        3.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        2.0,
        1.0,
        2.0,
        0.5,
        1.5,
        1.0,
        2.0,
        1.5,
        2.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      3
    ],
    "b_shape": [
      3,
      3,
      10
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 17.021475791931152
  }
}
```

State36 vs34, productNone, distance3.402807, target ratio7.003049, network ratio1.137719.
```json
{
  "stock": {
    "a": [
      2.5,
      2.0,
      2.0
    ],
    "b": [
      2.5,
      0.5,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      1.25,
      4.0,
      4.0
    ],
    "b": [
      5.0,
      0.25,
      1.5
    ]
  },
  "usage": {
    "a": [
      2.0,
      0.5,
      0.5
    ],
    "b": [
      0.5,
      2.0,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      3.0,
      4.0,
      4.0
    ]
  },
  "shared_K": {
    "a": 3.0,
    "b": 4.0
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.20007601380348206
  },
  "K_over_sigma": {
    "a": 54.647795807102476,
    "b": 19.992401507603333
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ]
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "case",
      "flat",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      11
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```


## phi five steepest plain pairs

State47 vs5, product0, distance6.720097, target ratio8.64968, network ratio8.344841.
```json
{
  "stock": {
    "a": [
      0.0,
      2.5,
      3.0
    ],
    "b": [
      0.0,
      0.0,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      5.0,
      3.0
    ],
    "b": [
      0.0,
      0.0,
      1.0
    ]
  },
  "usage": {
    "a": [
      0.5,
      0.5,
      1.0
    ],
    "b": [
      0.5,
      0.5,
      1.5
    ]
  },
  "capacity": {
    "a": [
      2.0,
      4.0,
      3.0
    ],
    "b": [
      2.0,
      2.0,
      3.0
    ]
  },
  "sigma": {
    "a": 0.26653265953063965,
    "b": 0.18083712458610535
  },
  "K_over_sigma": {
    "a": 7.503770845651608,
    "b": 11.05967596298349
  },
  "product_money": {
    "a": [
      1.1812682151794434,
      0.8796527981758118,
      0.824679970741272
    ],
    "b": [
      1.167167067527771,
      0.9989973306655884,
      1.1835588216781616
    ]
  },
  "line_cost_context": {
    "a": [
      0.7323530912399292,
      0.04512832313776016,
      0.17867860198020935
    ],
    "b": [
      0.27805882692337036,
      0.4221378564834595,
      0.1008775532245636
    ]
  },
  "holding_rate": {
    "a": [
      0.17861196398735046,
      0.14860276877880096,
      0.025889528915286064
    ],
    "b": [
      0.030068647116422653,
      0.12800514698028564,
      0.02128257416188717
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.8973331451416,
      28.462934494018555,
      12.9683198928833
    ],
    "b": [
      28.31630516052246,
      19.87741470336914,
      27.403060913085938
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7421040534973145,
        1.0
      ],
      [
        1.0,
        0.8180833458900452,
        1.0
      ],
      [
        1.0,
        0.9800848364830017,
        0.8967127203941345
      ]
    ],
    "b": [
      [
        1.0,
        0.7686300277709961,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.7471983432769775,
        1.2171036005020142
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "all_units",
      "case"
    ],
    "b": [
      "flat",
      "case",
      "case"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0
      ],
      [
        0.0,
        2.0,
        0.0
      ],
      [
        0.0,
        3.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      3
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 14.434741020202637
  }
}
```

State8 vs55, product2, distance4.965049, target ratio5.395573, network ratio1.359277.
```json
{
  "stock": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      2.0,
      3.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      1.3333333333333333,
      1.5,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.5,
      2.0,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      3.0,
      4.0,
      4.0
    ]
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.20007601380348206
  },
  "K_over_sigma": {
    "a": 45.539829839252064,
    "b": 12.495250942252083
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "case",
      "flat",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      11
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```

State14 vs30, product0, distance3.211052, target ratio2.644453, network ratio3.421981.
```json
{
  "stock": {
    "a": [
      0.0,
      0.0,
      1.5
    ],
    "b": [
      0.0,
      0.5,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      0.0,
      1.0
    ],
    "b": [
      0.0,
      1.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.5,
      1.0,
      1.5
    ],
    "b": [
      0.5,
      0.5,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      3.0
    ],
    "b": [
      2.0,
      2.0,
      2.0
    ]
  },
  "shared_K": {
    "a": 1.5,
    "b": 0.0
  },
  "sigma": {
    "a": 0.11864087730646133,
    "b": 0.20357680320739746
  },
  "K_over_sigma": {
    "a": 12.643197134536935,
    "b": 0.0
  },
  "product_money": {
    "a": [
      0.8031894564628601,
      1.0560274124145508,
      1.0356354713439941
    ],
    "b": [
      0.9380412697792053,
      1.1781229972839355,
      1.040274977684021
    ]
  },
  "line_cost_context": {
    "a": [
      0.5656718015670776,
      0.9947556853294373,
      0.6801257729530334
    ],
    "b": [
      0.6531673669815063,
      0.7069660425186157,
      0.5242656469345093
    ]
  },
  "holding_rate": {
    "a": [
      0.14435088634490967,
      0.10276773571968079,
      0.08557227998971939
    ],
    "b": [
      0.09952899813652039,
      0.023776790127158165,
      0.16787166893482208
    ]
  },
  "shortage_cost_context": {
    "a": [
      7.37809944152832,
      9.151352882385254,
      7.953845024108887
    ],
    "b": [
      8.182971000671387,
      28.705799102783203,
      7.590826988220215
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.8522014021873474,
        0.8285223841667175
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.2714964151382446,
        0.763250470161438
      ]
    ],
    "b": [
      [
        1.0,
        0.7559082508087158,
        1.0489692687988281
      ],
      [
        1.0,
        0.960185706615448,
        1.210067868232727
      ],
      [
        1.0,
        0.7503095865249634,
        1.2286580801010132
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.725670337677002,
        0.13716483116149902,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.725670337677002,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.13716483116149902,
        0.725670337677002
      ]
    ],
    "b": [
      [
        0.8593171834945679,
        0.07034140080213547,
        0.07034140080213547
      ],
      [
        0.07034140080213547,
        0.8593171834945679,
        0.07034140080213547
      ],
      [
        0.07034140080213547,
        0.07034140080213547,
        0.8593171834945679
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "incremental",
      "flat",
      "flat"
    ],
    "b": [
      "flat",
      "flat",
      "all_units"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0
      ],
      [
        0.0,
        1.0,
        2.0
      ],
      [
        0.0,
        1.0,
        2.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      3
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 19.55444622039795
  }
}
```

State54 vs26, product0, distance3.309314, target ratio2.434941, network ratio1.444749.
```json
{
  "stock": {
    "a": [
      0.0,
      2.0,
      1.5
    ],
    "b": [
      0.0,
      2.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      2.0,
      1.0
    ],
    "b": [
      0.0,
      4.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      1.0,
      1.5
    ],
    "b": [
      1.5,
      0.5,
      0.5
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      3.0
    ],
    "b": [
      3.0,
      2.0,
      2.0
    ]
  },
  "sigma": {
    "a": 0.11864087730646133,
    "b": 0.1961028277873993
  },
  "K_over_sigma": {
    "a": 12.643197134536935,
    "b": 7.649048292287723
  },
  "product_money": {
    "a": [
      0.8031894564628601,
      1.0560274124145508,
      1.0356354713439941
    ],
    "b": [
      0.9710822105407715,
      0.9024373888969421,
      1.0588990449905396
    ]
  },
  "line_cost_context": {
    "a": [
      0.5656718015670776,
      0.9947556853294373,
      0.6801257729530334
    ],
    "b": [
      0.041389741003513336,
      0.5568145513534546,
      0.8225541114807129
    ]
  },
  "holding_rate": {
    "a": [
      0.14435088634490967,
      0.10276773571968079,
      0.08557227998971939
    ],
    "b": [
      0.08169639110565186,
      0.13256433606147766,
      0.1039961725473404
    ]
  },
  "shortage_cost_context": {
    "a": [
      7.37809944152832,
      9.151352882385254,
      7.953845024108887
    ],
    "b": [
      26.787431716918945,
      20.3743839263916,
      24.944231033325195
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.8522014021873474,
        0.8285223841667175
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.2714964151382446,
        0.763250470161438
      ]
    ],
    "b": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.872801661491394,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.725670337677002,
        0.13716483116149902,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.725670337677002,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.13716483116149902,
        0.725670337677002
      ]
    ],
    "b": [
      [
        1.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "incremental",
      "flat",
      "flat"
    ],
    "b": [
      "all_units",
      "flat",
      "incremental"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      4
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 19.409332275390625
  }
}
```

State8 vs55, product1, distance4.785355, target ratio2.227389, network ratio0.5636729.
```json
{
  "stock": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      2.0,
      3.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      1.3333333333333333,
      1.5,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.5,
      2.0,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      3.0,
      4.0,
      4.0
    ]
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.20007601380348206
  },
  "K_over_sigma": {
    "a": 45.539829839252064,
    "b": 12.495250942252083
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "case",
      "flat",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      11
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```


## phi five steepest exact_weighted pairs

State47 vs5, product0, distance6.720097, target ratio8.64968, network ratio8.344841.
```json
{
  "stock": {
    "a": [
      0.0,
      2.5,
      3.0
    ],
    "b": [
      0.0,
      0.0,
      1.5
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      5.0,
      3.0
    ],
    "b": [
      0.0,
      0.0,
      1.0
    ]
  },
  "usage": {
    "a": [
      0.5,
      0.5,
      1.0
    ],
    "b": [
      0.5,
      0.5,
      1.5
    ]
  },
  "capacity": {
    "a": [
      2.0,
      4.0,
      3.0
    ],
    "b": [
      2.0,
      2.0,
      3.0
    ]
  },
  "sigma": {
    "a": 0.26653265953063965,
    "b": 0.18083712458610535
  },
  "K_over_sigma": {
    "a": 7.503770845651608,
    "b": 11.05967596298349
  },
  "product_money": {
    "a": [
      1.1812682151794434,
      0.8796527981758118,
      0.824679970741272
    ],
    "b": [
      1.167167067527771,
      0.9989973306655884,
      1.1835588216781616
    ]
  },
  "line_cost_context": {
    "a": [
      0.7323530912399292,
      0.04512832313776016,
      0.17867860198020935
    ],
    "b": [
      0.27805882692337036,
      0.4221378564834595,
      0.1008775532245636
    ]
  },
  "holding_rate": {
    "a": [
      0.17861196398735046,
      0.14860276877880096,
      0.025889528915286064
    ],
    "b": [
      0.030068647116422653,
      0.12800514698028564,
      0.02128257416188717
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.8973331451416,
      28.462934494018555,
      12.9683198928833
    ],
    "b": [
      28.31630516052246,
      19.87741470336914,
      27.403060913085938
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7421040534973145,
        1.0
      ],
      [
        1.0,
        0.8180833458900452,
        1.0
      ],
      [
        1.0,
        0.9800848364830017,
        0.8967127203941345
      ]
    ],
    "b": [
      [
        1.0,
        0.7686300277709961,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.7471983432769775,
        1.2171036005020142
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "all_units",
      "case"
    ],
    "b": [
      "flat",
      "case",
      "case"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0
      ],
      [
        0.0,
        2.0,
        0.0
      ],
      [
        0.0,
        3.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      3
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 14.434741020202637
  }
}
```

State8 vs55, product2, distance4.965049, target ratio5.395573, network ratio1.359277.
```json
{
  "stock": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      2.0,
      3.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      1.3333333333333333,
      1.5,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.5,
      2.0,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      3.0,
      4.0,
      4.0
    ]
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.20007601380348206
  },
  "K_over_sigma": {
    "a": 45.539829839252064,
    "b": 12.495250942252083
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "case",
      "flat",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      11
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```

State2 vs11, product1, distance2.693778, target ratio2.853223, network ratio0.8265058.
```json
{
  "stock": {
    "a": [
      4.0,
      1.0,
      0.5
    ],
    "b": [
      0.0,
      1.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      2.6666666666666665,
      1.0,
      1.0
    ],
    "b": [
      0.0,
      1.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.5,
      1.0,
      0.5
    ],
    "b": [
      1.0,
      1.0,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      3.0,
      3.0
    ],
    "b": [
      2.0,
      4.0,
      3.0
    ]
  },
  "shared_K": {
    "a": 3.0,
    "b": 2.0
  },
  "sigma": {
    "a": 0.19727256894111633,
    "b": 0.29555535316467285
  },
  "K_over_sigma": {
    "a": 15.207385477377073,
    "b": 6.766921927093879
  },
  "product_money": {
    "a": [
      1.0810811519622803,
      1.0432335138320923,
      1.1591925621032715
    ],
    "b": [
      0.9272822737693787,
      0.8325477838516235,
      0.9191650152206421
    ]
  },
  "line_cost_context": {
    "a": [
      0.9387537837028503,
      0.2511703670024872,
      0.07062055915594101
    ],
    "b": [
      0.34802380204200745,
      0.9412389993667603,
      0.3473035395145416
    ]
  },
  "holding_rate": {
    "a": [
      0.021724790334701538,
      0.07978282123804092,
      0.055331580340862274
    ],
    "b": [
      0.032386209815740585,
      0.02001790516078472,
      0.07293637841939926
    ]
  },
  "shortage_cost_context": {
    "a": [
      25.789480209350586,
      19.715539932250977,
      12.029912948608398
    ],
    "b": [
      21.394084930419922,
      24.66679573059082,
      9.99281120300293
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.1234842538833618,
        1.0728893280029297
      ],
      [
        1.0,
        1.108414888381958,
        1.2916780710220337
      ]
    ],
    "b": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.7847699522972107,
        1.2900843620300293
      ],
      [
        1.0,
        0.7196739912033081,
        1.2320241928100586
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "incremental",
      "incremental"
    ],
    "b": [
      "case",
      "flat",
      "all_units"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      5
    ],
    "max_abs_difference": 4.3243248446215405
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 4.951255798339844
  }
}
```

State54 vs26, product0, distance3.309314, target ratio2.434941, network ratio1.444749.
```json
{
  "stock": {
    "a": [
      0.0,
      2.0,
      1.5
    ],
    "b": [
      0.0,
      2.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      0.0,
      2.0,
      1.0
    ],
    "b": [
      0.0,
      4.0,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      1.0,
      1.5
    ],
    "b": [
      1.5,
      0.5,
      0.5
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      3.0
    ],
    "b": [
      3.0,
      2.0,
      2.0
    ]
  },
  "sigma": {
    "a": 0.11864087730646133,
    "b": 0.1961028277873993
  },
  "K_over_sigma": {
    "a": 12.643197134536935,
    "b": 7.649048292287723
  },
  "product_money": {
    "a": [
      0.8031894564628601,
      1.0560274124145508,
      1.0356354713439941
    ],
    "b": [
      0.9710822105407715,
      0.9024373888969421,
      1.0588990449905396
    ]
  },
  "line_cost_context": {
    "a": [
      0.5656718015670776,
      0.9947556853294373,
      0.6801257729530334
    ],
    "b": [
      0.041389741003513336,
      0.5568145513534546,
      0.8225541114807129
    ]
  },
  "holding_rate": {
    "a": [
      0.14435088634490967,
      0.10276773571968079,
      0.08557227998971939
    ],
    "b": [
      0.08169639110565186,
      0.13256433606147766,
      0.1039961725473404
    ]
  },
  "shortage_cost_context": {
    "a": [
      7.37809944152832,
      9.151352882385254,
      7.953845024108887
    ],
    "b": [
      26.787431716918945,
      20.3743839263916,
      24.944231033325195
    ]
  },
  "price_regime": {
    "a": 2,
    "b": 1
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.8522014021873474,
        0.8285223841667175
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        1.2714964151382446,
        0.763250470161438
      ]
    ],
    "b": [
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.872801661491394,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ]
  },
  "price_transition": {
    "a": [
      [
        0.725670337677002,
        0.13716483116149902,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.725670337677002,
        0.13716483116149902
      ],
      [
        0.13716483116149902,
        0.13716483116149902,
        0.725670337677002
      ]
    ],
    "b": [
      [
        1.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "incremental",
      "flat",
      "flat"
    ],
    "b": [
      "all_units",
      "flat",
      "incremental"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        1.0,
        2.0,
        3.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      4
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 19.409332275390625
  }
}
```

State8 vs55, product1, distance4.785355, target ratio2.227389, network ratio0.5636729.
```json
{
  "stock": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      2.0,
      3.0,
      0.0
    ]
  },
  "current_cover": {
    "a": [
      3.0,
      0.0,
      0.0
    ],
    "b": [
      1.3333333333333333,
      1.5,
      0.0
    ]
  },
  "usage": {
    "a": [
      1.0,
      0.5,
      0.5
    ],
    "b": [
      1.5,
      2.0,
      1.0
    ]
  },
  "capacity": {
    "a": [
      4.0,
      2.0,
      2.0
    ],
    "b": [
      3.0,
      4.0,
      4.0
    ]
  },
  "sigma": {
    "a": 0.0548969991505146,
    "b": 0.20007601380348206
  },
  "K_over_sigma": {
    "a": 45.539829839252064,
    "b": 12.495250942252083
  },
  "product_money": {
    "a": [
      0.8383423686027527,
      0.940416693687439,
      1.062398910522461
    ],
    "b": [
      1.0552115440368652,
      0.9808008074760437,
      0.9386586546897888
    ]
  },
  "line_cost_context": {
    "a": [
      0.24895714223384857,
      0.33824294805526733,
      0.6528086066246033
    ],
    "b": [
      0.7862062454223633,
      0.8174879550933838,
      0.7903296947479248
    ]
  },
  "holding_rate": {
    "a": [
      0.17634586989879608,
      0.08233977854251862,
      0.08991049230098724
    ],
    "b": [
      0.02176463045179844,
      0.08088725060224533,
      0.12774190306663513
    ]
  },
  "shortage_cost_context": {
    "a": [
      17.291833877563477,
      11.889449119567871,
      7.032007217407227
    ],
    "b": [
      25.101110458374023,
      10.3130464553833,
      12.936503410339355
    ]
  },
  "price_regime": {
    "a": 1,
    "b": 0
  },
  "posted_relative_prices": {
    "a": [
      [
        1.0,
        0.7649266123771667,
        1.0
      ],
      [
        1.0,
        0.8642980456352234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ]
    ],
    "b": [
      [
        1.0,
        0.8741817474365234,
        1.0
      ],
      [
        1.0,
        1.0,
        1.0
      ],
      [
        1.0,
        0.8669838905334473,
        1.247048020362854
      ]
    ]
  },
  "menu_kind": {
    "a": [
      "flat",
      "flat",
      "case"
    ],
    "b": [
      "case",
      "flat",
      "pack"
    ]
  },
  "quantities": {
    "a": [
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0
      ],
      [
        0.0,
        1.0,
        2.0,
        0.0,
        0.0
      ],
      [
        0.0,
        2.0,
        0.0,
        0.0,
        0.0
      ]
    ],
    "b": [
      [
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      [
        0.0,
        3.0,
        2.0,
        4.0,
        1.0,
        4.0,
        3.0,
        2.0,
        4.0,
        3.0,
        4.0
      ]
    ]
  },
  "cash": {
    "a_shape": [
      3,
      3,
      5
    ],
    "b_shape": [
      3,
      3,
      11
    ],
    "max_abs_difference": null
  },
  "context": {
    "a_shape": [
      3,
      32
    ],
    "b_shape": [
      3,
      32
    ],
    "max_abs_difference": 7.809276580810547
  }
}
```

Full per-product distributions, every directed pair/shared support and all raw state/menu descriptors are in results.json, pairs.json and states.json. No selection worlds were evaluated.
