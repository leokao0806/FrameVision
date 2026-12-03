# C4 case table

Splits: dev, test. ✓ = prediction equals the gold frames exactly.

- combo_qwen_best: seed 42
- sig_e4_fusion_global_asl: seed 42
- sig_e2_vision_global: seed 42

| split | image | gold | combo_qwen_best (best) | qwen_image_only | qwen_2a | qwen_2a_fulltext | sig_e4_fusion_global_asl | sig_e2_vision_global |
|---|---|---|---|---|---|---|---|---|
| dev | EN_M_TRAIN_12.jpg | Security_and_defense | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Cultural_identity, Security_and_defense ✗ | None ✗ |
| dev | EN_M_TRAIN_15.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Crime_and_punishment, Health_and_safety, Security_and_defense ✗ | Security_and_defense ✓ |
| dev | EN_M_TRAIN_16.jpg | Security_and_defense | Health_and_safety, Security_and_defense ✗ | Health_and_safety, Security_and_defense ✗ | Health_and_safety, Security_and_defense ✗ | Health_and_safety, Security_and_defense ✗ | Crime_and_punishment, Health_and_safety, Security_and_defense ✗ | None ✗ |
| dev | EN_M_TRAIN_20.jpg | Morality | None ✗ | Quality_of_life ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ |
| dev | EN_M_TRAIN_23.jpg | None | Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Health_and_safety, Security_and_defense ✗ | None ✓ |
| dev | EN_M_TRAIN_25.jpg | Political | Political ✓ | Cultural_identity ✗ | Cultural_identity ✗ | Cultural_identity ✗ | Crime_and_punishment, Health_and_safety, Political, Security_and_defense ✗ | Political ✓ |
| dev | EN_M_TRAIN_26.jpg | Political | Political ✓ | Political ✓ | Cultural_identity, Public_opinion, Quality_of_life ✗ | Cultural_identity, Health_and_safety, Public_opinion ✗ | Cultural_identity, Political ✗ | None ✗ |
| dev | EN_M_TRAIN_32.jpg | External_regulation_and_reputation | Political ✗ | Political ✗ | Political ✗ | Political ✗ | Political ✗ | Political ✗ |
| dev | EN_M_TRAIN_33.jpg | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ |
| dev | EN_M_TRAIN_38.jpg | Health_and_safety, Quality_of_life | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ |
| dev | EN_M_TRAIN_41.jpg | Health_and_safety, Quality_of_life | Quality_of_life, Security_and_defense ✗ | Quality_of_life, Security_and_defense ✗ | Health_and_safety, Quality_of_life, Security_and_defense ✗ | Health_and_safety, Quality_of_life, Security_and_defense ✗ | None ✗ | Security_and_defense ✗ |
| dev | EN_M_TRAIN_47.jpg | None | None ✓ | Capacity_and_resources ✗ | Capacity_and_resources, Economic ✗ | Capacity_and_resources, Economic ✗ | None ✓ | None ✓ |
| dev | EN_M_TRAIN_54.jpg | Security_and_defense | Health_and_safety ✗ | Health_and_safety, Policy_prescription_and_evaluation ✗ | Health_and_safety, Policy_prescription_and_evaluation ✗ | Health_and_safety, Legality_Constitutionality_and_jurisprudence, Policy_prescription_and_evaluation ✗ | Political, Quality_of_life ✗ | None ✗ |
| dev | EN_M_TRAIN_55.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ |
| dev | EN_M_TRAIN_57.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Crime_and_punishment, Security_and_defense ✗ | Security_and_defense ✓ |
| dev | EN_M_TRAIN_61.jpg | Quality_of_life | Health_and_safety ✗ | Health_and_safety ✗ | Health_and_safety, Morality ✗ | Health_and_safety ✗ | Quality_of_life ✓ | Quality_of_life ✓ |
| dev | EN_M_TRAIN_69.jpg | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ |
| dev | EN_M_TRAIN_70.jpg | Health_and_safety | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Health_and_safety ✓ | Health_and_safety ✓ | None ✗ |
| dev | EN_M_TRAIN_83.jpg | Crime_and_punishment | Crime_and_punishment ✓ | Crime_and_punishment, Health_and_safety ✗ | Crime_and_punishment ✓ | Crime_and_punishment ✓ | Security_and_defense ✗ | None ✗ |
| dev | EN_M_TRAIN_90.png | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ |
| test | EN_M_TRAIN_1.webp | Cultural_identity | Quality_of_life ✗ | Quality_of_life ✗ | Political ✗ | Quality_of_life ✗ | None ✗ | None ✗ |
| test | EN_M_TRAIN_11.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Health_and_safety, Quality_of_life, Security_and_defense ✗ | Health_and_safety, Security_and_defense ✗ | Crime_and_punishment, Health_and_safety, Security_and_defense ✗ | Health_and_safety ✗ |
| test | EN_M_TRAIN_13.jpg | Security_and_defense | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Crime_and_punishment, Health_and_safety, Quality_of_life ✗ | None ✗ |
| test | EN_M_TRAIN_14.jpg | Crime_and_punishment | Crime_and_punishment ✓ | Crime_and_punishment ✓ | Crime_and_punishment ✓ | Crime_and_punishment ✓ | Crime_and_punishment, Security_and_defense ✗ | None ✗ |
| test | EN_M_TRAIN_2.webp | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ |
| test | EN_M_TRAIN_21.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Crime_and_punishment, Security_and_defense ✗ | Security_and_defense ✓ |
| test | EN_M_TRAIN_24.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Health_and_safety, Security_and_defense ✗ | Security_and_defense ✓ |
| test | EN_M_TRAIN_27.jpg | None | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | None ✓ | Quality_of_life ✗ |
| test | EN_M_TRAIN_28.jpg | Fairness_and_equality | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Health_and_safety, Security_and_defense ✗ | Health_and_safety ✗ |
| test | EN_M_TRAIN_34.webp | None | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | None ✓ | Quality_of_life ✗ |
| test | EN_M_TRAIN_35.jpg | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ |
| test | EN_M_TRAIN_36.jpg | External_regulation_and_reputation, Political | Political ✗ | Political ✗ | Political ✗ | Political ✗ | Political ✗ | Political ✗ |
| test | EN_M_TRAIN_39.jpg | Quality_of_life, Security_and_defense | Crime_and_punishment ✗ | Crime_and_punishment ✗ | Crime_and_punishment, Policy_prescription_and_evaluation ✗ | Crime_and_punishment, Policy_prescription_and_evaluation ✗ | Health_and_safety, Security_and_defense ✗ | None ✗ |
| test | EN_M_TRAIN_4.jpeg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Health_and_safety, Quality_of_life, Security_and_defense ✗ | Health_and_safety, Quality_of_life, Security_and_defense ✗ | Crime_and_punishment, Health_and_safety, Security_and_defense ✗ | Health_and_safety ✗ |
| test | EN_M_TRAIN_42.jpg | Health_and_safety, Quality_of_life | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ |
| test | EN_M_TRAIN_45.jpg | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | None ✗ |
| test | EN_M_TRAIN_48.png | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political ✓ |
| test | EN_M_TRAIN_5.jpg | Fairness_and_equality, Morality, Political, Public_opinion | Political, Public_opinion ✗ | Political, Public_opinion ✗ | Public_opinion ✗ | Public_opinion ✗ | Cultural_identity, Political, Public_opinion ✗ | None ✗ |
| test | EN_M_TRAIN_52.jpg | Economic | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ |
| test | EN_M_TRAIN_56.jpg | Political | Cultural_identity ✗ | Cultural_identity ✗ | Morality ✗ | Morality ✗ | None ✗ | None ✗ |
| test | EN_M_TRAIN_59.jpg | Morality | None ✗ | Quality_of_life ✗ | Health_and_safety ✗ | Health_and_safety ✗ | Health_and_safety ✗ | None ✗ |
| test | EN_M_TRAIN_63.jpg | Political | Political ✓ | Political ✓ | Health_and_safety ✗ | Health_and_safety ✗ | Political ✓ | Political ✓ |
| test | EN_M_TRAIN_64.jpg | None | Political ✗ | Political ✗ | Political ✗ | Political ✗ | Policy_prescription_and_evaluation, Political, Public_opinion ✗ | Political ✗ |
| test | EN_M_TRAIN_66.jpg | Political, Public_opinion | Public_opinion ✗ | Legality_Constitutionality_and_jurisprudence, Public_opinion ✗ | Legality_Constitutionality_and_jurisprudence ✗ | Public_opinion ✗ | Crime_and_punishment, Political, Public_opinion ✗ | Political ✗ |
| test | EN_M_TRAIN_67.jpg | Political | None ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | None ✗ | None ✗ |
| test | EN_M_TRAIN_68.jpg | None | Cultural_identity, Health_and_safety ✗ | Cultural_identity, Health_and_safety ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Cultural_identity ✗ | None ✓ |
| test | EN_M_TRAIN_71.jpg | Quality_of_life | Quality_of_life ✓ | Policy_prescription_and_evaluation, Quality_of_life ✗ | Quality_of_life ✓ | Quality_of_life ✓ | Political ✗ | None ✗ |
| test | EN_M_TRAIN_73.jpg | Health_and_safety | None ✗ | Health_and_safety ✓ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | None ✗ |
| test | EN_M_TRAIN_75.jpg | Political | Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Political, Security_and_defense ✗ | Political ✓ |
| test | EN_M_TRAIN_76.jpg | Political | Political ✓ | Political ✓ | Political ✓ | Political ✓ | Political, Public_opinion ✗ | Political ✓ |
| test | EN_M_TRAIN_77.png | Security_and_defense | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Health_and_safety, Security_and_defense ✗ | None ✗ |
| test | EN_M_TRAIN_78.jpg | Morality | Public_opinion ✗ | Public_opinion ✗ | Political, Public_opinion ✗ | Political, Public_opinion ✗ | Crime_and_punishment, Cultural_identity, Public_opinion ✗ | None ✗ |
| test | EN_M_TRAIN_79.jpg | Fairness_and_equality | Security_and_defense ✗ | Public_opinion, Security_and_defense ✗ | Security_and_defense ✗ | Security_and_defense ✗ | Political, Security_and_defense ✗ | Security_and_defense ✗ |
| test | EN_M_TRAIN_8.jpg | Security_and_defense | Health_and_safety, Security_and_defense ✗ | Health_and_safety, Security_and_defense ✗ | Security_and_defense ✓ | Health_and_safety ✗ | Crime_and_punishment, Health_and_safety, Security_and_defense ✗ | Health_and_safety ✗ |
| test | EN_M_TRAIN_82.jpg | External_regulation_and_reputation | Policy_prescription_and_evaluation ✗ | Policy_prescription_and_evaluation ✗ | Health_and_safety, Policy_prescription_and_evaluation ✗ | Health_and_safety, Policy_prescription_and_evaluation ✗ | Political ✗ | Political ✗ |
| test | EN_M_TRAIN_84.jpg | Policy_prescription_and_evaluation, Political | Economic ✗ | Capacity_and_resources, Economic ✗ | Economic ✗ | Economic ✗ | None ✗ | Quality_of_life ✗ |
| test | EN_M_TRAIN_89.jpg | Security_and_defense | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Security_and_defense ✓ | Crime_and_punishment, Health_and_safety, Security_and_defense ✗ | None ✗ |
| test | EN_M_TRAIN_9.webp | Crime_and_punishment | Health_and_safety, Quality_of_life ✗ | Health_and_safety, Quality_of_life ✗ | Health_and_safety, Quality_of_life ✗ | Health_and_safety ✗ | None ✗ | None ✗ |
| test | EN_M_TRAIN_91.jpg | Security_and_defense | None ✗ | Health_and_safety ✗ | Health_and_safety ✗ | Health_and_safety ✗ | Cultural_identity, Quality_of_life ✗ | Quality_of_life ✗ |
| test | EN_M_TRAIN_92.jpg | None | None ✓ | Health_and_safety ✗ | Quality_of_life ✗ | Quality_of_life ✗ | Cultural_identity, Political ✗ | None ✓ |
