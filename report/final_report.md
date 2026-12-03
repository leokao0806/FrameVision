# Seeing the Frame: Image-Level Framing in News (SemEval-2027 Task 9)
^**CS 5134/6034 Natural Language Processing, Fall 2026. Team FrameVision (Team 1)**
^Leo Kao (kaoch@mail.uc.edu), En-Shuo Zhang (zhangeo@mail.uc.edu), University of Cincinnati

<!--
FINAL, 2026-12-03. Results locked on 2026-12-03 (results/LOCKED); C1, C2 and C4 were rerun with the test articles afterwards.
The table:main, table:ablation and table:per_label markers are filled by report/build_tables.py from results/subtask2_final.json.
Every 0.xxx number must come from a results JSON (report/check_numbers.py). Do not type numbers by hand.
Writing rule (instructor comment 3): paragraphs, conclusion first; at most 3 bulleted lists in the whole report.
A figure line may carry its width in inches: ![Caption|4.2](path).
-->

## 1. Introduction

**Framing is a choice about which side of an issue to show, and news photographs make that choice too.** A report on a border crossing can be about security, about the economy or about human suffering, depending on what it emphasizes. Computational work on framing has mostly studied text (Card et al., 2015; Piskorski et al., 2023), but editors also choose a photograph, and readers often see it first. SemEval-2027 Task 9 asks which of 14 generic frames a news *image* conveys. We work on its Subtask 2 in English: the input is an article and its photograph, and the output is the set of frames the photograph conveys, predicted either without the article's gold text frames (2a) or with them (2b).

**Four observations shaped our system, and we treat the last two as hypotheses to test.** First (M1), the image is not a copy of the text. In the labeled training and development articles, an article's paragraphs carry about five frames while its image carries about one, and copying the text frames onto the image reaches recall 0.787 but precision only 0.162 (Section 9.1). A model must therefore look at the image, and the text can only serve as context. Second (M2), the data is small: a few hundred labeled training images, 20 development images and 40 test images. We therefore start from trivial baselines, frozen encoders and a zero-shot vision-language model (VLM), and attach a confidence interval to every comparison. Third (M3), framing cues are often local, such as a protest sign, a police badge or a flag, and one vector for the whole image may dilute them. We therefore add image regions and let the text act as the query in cross-attention, so that the article decides *where to look* instead of injecting its own frames. Fourth (M4), the labels are sparse, since most images have one frame out of 15 possible labels, so we train with Asymmetric Loss (ASL). Experiments E2–E7 test M3 and M4 (Section 8.2).

**This report makes three contributions (Section 2).** First, we show that an image usually conveys one of its article's five frames, and that giving a zero-shot VLM the article, at any length, makes it add article frames the image does not show: on our test set Qwen2.5-VL falls from Micro F1 0.417 with the image alone to between 0.333 and 0.370 with text. Second, we build a small fusion model on frozen SigLIP features, with region-aware variants; its best configuration (E4, without regions) scores 0.430, within noise of the VLM, and unlike the VLM it can answer that an image has no frame. Third, we fixed the selection rule and the main comparisons in advance and report a bootstrap interval for every Subtask 2 test score; under that rule the selected system, a combination of the two (E9, 0.443), is not significantly better than the VLM alone or than always predicting the most frequent label, and we report it that way.

## 2. Our Key Ideas

**K1. The image picks one of the article's frames, and showing a VLM more text pulls it toward the article.** In 67% of the 307 labeled articles every image frame is also one of the article's text frames, and in another 19% the image shares none of them (Section 9.1). The difficulty is therefore not that image and text disagree, but that the image *selects* one of the article's five frames and none of our systems could tell from the text which one. A VLM that reads the article cannot tell either: with the title and the first 1,500 characters, Qwen2.5-VL adds 14 labels on our 40 test images, 9 of them article frames and none of them correct (Section 9.2), and the title alone or the full text behaves the same way. This was the result we did not expect: more context made the model worse, and our comparison of the image and text gold labels explains why.

**K2. Open-vocabulary regions from a frame-neutral prompt, with text as the attention query.** Framing cues are often local, so we cut each photograph into regions with Grounding DINO, prompted only with neutral physical nouns (person, crowd, face, sign, text, building, vehicle, object) and no frame words, so that the detector decomposes the scene without injecting label priors. A small head on frozen SigLIP features then lets the article's lead tokens query the whole image and its regions through cross-attention, trained with ASL; the text decides where to look instead of contributing its own frames. The outcome is mixed, and we report it as such. Regions raise the image-only model's test Micro F1 from 0.389 (E2) to 0.446 (E3) but lower its development score; the full model with regions (E7, 0.422) is not above the same model without them (E4, 0.430); and adding text through cross-attention (E4 against E2, +0.041, 95% interval [−0.033, 0.122]) is not significant. The comparison against COCO regions that we registered was not run (Section 7).

**K3. With 20 development and 40 test images, evaluation discipline decides what we can claim.** We split by article and show that a paragraph-level split inflates a text baseline's Micro F1 from 0.203 to 0.292 (Section 9.6). We fixed the model-selection rule and four primary comparisons before running any new experiment, we disclose the later decisions that test results influenced (Section 7), and we report an article-level bootstrap interval for every Subtask 2 test score. The consequence is a modest claim: the rule selects E9, whose test interval against both the most frequent label and Qwen on the image alone includes zero, and the trained model that is best on test (E3) is not the one that development picks (E4).

## 3. Task and Data

**Each example is a news article with one photograph, and the target is the set of frames the photograph conveys.** The 14 frames are the generic framing dimensions of Card et al. (2015), such as Economic, Security and defense, Health and safety, Quality of life and Political; an image with no frame is labeled None, which the official scorer treats as a 15th label. The official metric is multi-label Micro F1, which pools true and false positives over all labels; we also report Macro F1 and Hamming loss. Subtask 1, the text side of the task, labels each paragraph with the same frames; we include it as a secondary result (Section 8.3). A trial example shows why copying text frames is not enough: article `EN_TRIAL_5` has the gold text frames Legality, Policy, Crime, Security and Health, but its image is labeled only Public opinion.

**We hold out our course development and test sets from the labeled English training release, because the official development set has no labels.** The second-batch English data has 97 labeled articles, each with one image; Table 1 shows how we use it. The split shuffles article IDs with a fixed seed and never reads labels; the 5 public trial articles are forced into training because we had scored them in earlier work, and articles that share an image or a text stay on the same side. No paragraph, article or image is an exact copy across training and development or test; we did not check for paraphrases, translations or cropped images. One test image counts twice: `EN_M_TRAIN_4` and `EN_M_TRAIN_11` share a photograph and the same gold label, and both are in our test set. The organizers' revised release later dropped `EN_M_TRAIN_4`; every number in this report uses the original 40 test images.

| Part | Subtask 2 (images) | Subtask 1 (paragraphs) |
|---|---|---|
| Train | 437 English (37 second-batch + 400 first-batch); Image LR also uses 100 BG, 105 PT, 5 RU = 647 | 708 English (456 from the 37 articles + 252 SemEval-2023); the starter model uses the 8,568 multilingual paragraphs, minus those with no frame |
| Course dev | 20 images | 161 paragraphs in 20 articles |
| Course test | 40 images | 432 paragraphs in 40 articles (123 None) |

^*Table 1. Data used. Training sets differ by model family: the trained models E1–E7 use the 437 English images, Image LR the 647.*

**The models never saw the course test set during training or selection.** Thresholds, epochs, the combination weight and prompt versions were chosen on the development set only. Section 7 describes the rules we fixed before every new experiment and the two times test results influenced a decision.

## 4. Related Work

**Framing detection began as a text problem, and multimodal framing is new.** Card et al. (2015) defined the general-purpose framing dimensions from which the task's 14 frames come, and SemEval-2023 Task 3 (Piskorski et al., 2023) asked systems to find them in news text in nine languages; our Subtask 1 baselines and part of their training data come from this line. The closest multimodal work, Arora et al. (2025), prompts large vision-language models with frame definitions to label news text and images at scale and compares the two modalities, but it uses the models as annotators. We adapt their definition-based prompt with structured output, measure it against human gold labels on a held-out set, and compare it with supervised models.

**Our models combine standard components.** SigLIP (Zhai et al., 2023) gives frozen image and text features, DeBERTa-v3 (He et al., 2023) gives the text features of our baselines and Subtask 1 models, and Qwen2.5-VL (Bai et al., 2025) is the zero-shot VLM. Asymmetric Loss (Ridnik et al., 2021) down-weights the many easy negatives of sparse multi-label problems. Grounding DINO (Liu et al., 2024) detects boxes for free-text phrases, unlike Faster R-CNN (Ren et al., 2015), whose fixed COCO classes miss signs, crowds and printed text. The fusion layer is standard multi-head cross-attention (Vaswani et al., 2017). For significance we use the paired bootstrap recommended for NLP (Berg-Kirkpatrick et al., 2012), resampling whole articles because an article's paragraphs and image are not independent.

## 5. Resources

| Resource | Use | URL |
|---|---|---|
| Task data, starter kit, official scorers | Data, Subtask 1 starter, scoring | https://propaganda.math.unipd.it/semeval2027task9/ |
| mm-framing-baselines | Source of first-batch images | https://github.com/YovaKem/mm-framing-baselines |
| SemEval-2023 Task 3 data | 252 extra Subtask 1 training paragraphs | https://propaganda.math.unipd.it/semeval2023task3/ |
| PyTorch 2.11 / 2.15 | Training (2.11 baselines, 2.15 trained models) | https://pytorch.org |
| Transformers 5.22 | Model loading | https://github.com/huggingface/transformers |
| scikit-learn 1.9 | Logistic regression, TF-IDF | https://scikit-learn.org |
| SigLIP base-patch16-224 | Image encoder (Image LR, E2–E7); text encoder (E1, E4–E7) | https://huggingface.co/google/siglip-base-patch16-224 |
| DeBERTa-v3-large | Text encoder (baselines, Subtask 1) | https://huggingface.co/microsoft/deberta-v3-large |
| XLM-RoBERTa base | Subtask 1 starter | https://huggingface.co/FacebookAI/xlm-roberta-base |
| Grounding DINO tiny | Open-vocabulary regions (E3, E6, E7) | https://huggingface.co/IDEA-Research/grounding-dino-tiny |
| Qwen2.5-VL 7B via Ollama | Zero-shot VLM | https://ollama.com/library/qwen2.5vl |

^*Table 2. External resources. Everything else in the code zip is our own.*

## 6. Methods

**6.1 Baselines.** Three trivial baselines set the floor: random labels drawn from training frequencies (reference only), always predicting the most frequent training label (Political), and, for 2b, copying the gold text frames. Image LR trains one-vs-rest logistic regression on frozen SigLIP image embeddings. Text LR does the same on the mean of an article's frozen DeBERTa-v3-large paragraph vectors. Late fusion averages the image and text probabilities; for 2b it also averages a logistic regression on the gold text frames. Each thresholded model picks its threshold on the development set.

**6.2 Zero-shot VLM.** We run Qwen2.5-VL 7B locally with temperature 0. The prompt lists the 14 frame definitions, asks for the frames conveyed by the *image itself*, and requires a JSON answer; no reply failed to parse. Six prompt variants differ only in what they add: the image alone; the image alone with an explicit None option and its definition (E10); the image with the article title (E12a); with the title and the first 1,500 characters (2a); with the full article (E12b); and with the title, the first 1,500 characters and the gold text frames (2b). The longest full-text prompt fits in the 8,192-token context window, so no prompt was silently cut.

**6.3 Region-aware fusion model.** Frozen SigLIP encoders embed the whole image and up to 3 region crops into 4 visual tokens, and the first 64 tokens of the lowercased article into text tokens (Figure 1). Two trainable linear layers project both to 512 dimensions; 8-head cross-attention uses the text tokens as queries over the visual tokens as keys and values, followed by a residual connection with layer normalization, a feed-forward block with 10% dropout, masked mean pooling over the real text tokens, and a two-layer classifier with 14 outputs (3.03M trainable parameters). Models train for 15 epochs with AdamW (learning rate 1e-4, cosine schedule) and ASL (γ− = 4, γ+ = 1, margin 0.05); at inference, an image whose 14 probabilities are all below the development-selected threshold is labeled None. Seven variants isolate each choice: E1 (text only), E2 (whole image only), E3 (whole image and regions, self-attention), E4 (whole image and text), E5 (average of the E1 and E2 probabilities, exploratory), E6 (whole image, regions and text, with binary cross-entropy) and E7 (the same with ASL). In E4 the image is a single token, so every text token attends to it with weight 1 and cross-attention reduces to adding the projected image vector to each text token; only E6 and E7 can choose among regions.

![Architecture|6.3](../assets/architecture.png)
^*Figure 1. The region-aware fusion model (E7): a 3.03M-parameter cross-attention head over cached frozen SigLIP tokens.*

**6.4 Open-vocabulary regions.** Grounding DINO tiny runs offline with one frame-neutral prompt, "person. crowd. face. sign. text. building. vehicle. object.", at box and text thresholds of 0.25. Candidate boxes are sorted by confidence and area, boxes that overlap an already chosen box by more than 70% IoU are dropped, and the top 3 are cropped as rectangles, which keeps the scene context around each object. If fewer than 3 boxes survive, the missing slots are filled with fixed crops (center, upper, left, right, lower, full image). Across the 497 English images, 1,391 of the 1,491 crop slots (93.3%) are real detections, and 5 images (1.0%) have none.

**6.5 Combination with the VLM (E9).** E9 asks whether the VLM and the best trained model make different mistakes. For each image and label, the score is α times the VLM's 0/1 decision plus (1 − α) times the trained model's probability, and the label is predicted when the score passes a threshold. We choose α from {0.25, 0.5, 0.75} and the threshold from 0.05 to 0.95 in steps of 0.05 on the development set, separately for each of the trained model's three seeds, with ties going to the smaller α and then the smaller threshold. With E4 as the best trained model, the development set chose α = 0.25 for all three seeds. The same procedure with Image LR in place of E4 (exploratory) chose a setting that reproduces Qwen on the image alone exactly.

**Models read different amounts of the article, which matters for the question of why text hurts (Table 3).**

| Model | Text it reads |
|---|---|
| Qwen 2a, 2b | Title + first 1,500 characters (2b also gets the gold text frames) |
| Qwen E12a / E12b | Title only / full article |
| Text LR, late fusion | Full article, each paragraph encoded separately, then averaged |
| E1, E4–E7 | First 64 SigLIP tokens of the article, which starts with the title (about the title and the lead sentence) |

^*Table 3. Text input per model.*

## 7. Experimental Setup

**All models are scored by the unmodified official scorer through one shared evaluation layer.** Every model writes its development and test predictions in the official file format, and the evaluation code calls the official Subtask 2 scorer on them; our own metric code must agree with the scorer, and it did for every file. Trained models run with seeds 13, 42 and 2026 and are reported as the mean over seeds; the baselines and the VLM (temperature 0) run once. An earlier number in our repository README (Micro F1 0.4421 for an intermediate fusion model) came from one early checkpoint and a re-implemented 14-class metric, and is withdrawn.

**Confidence intervals resample whole articles.** We draw 2,000 bootstrap samples of test articles with a fixed seed. For a multi-seed model, each sample scores every seed and averages them. A paired comparison scores both models on the same samples and reports the 95% interval of the difference.

**We fixed the selection rule and the main comparisons before running any new experiment.** Both were committed to the repository first. The best model is the one with the highest seed-averaged development Micro F1, with ties going to the simpler model; models added after registration are exploratory and cannot become the best model. Four comparisons are primary:

1. the best model against always predicting the most frequent label;
2. the best model against Qwen on the image alone;
3. Grounding DINO against COCO regions in the full model, which could not be computed because the COCO models were not run;
4. E4 against E2, whether text helps the trained model.

All other comparisons are exploratory and not corrected for multiple testing.

**Test results influenced two later decisions, and we disclose both.** First, on 2026-11-10, to answer the instructor's question on why text hurts the VLM, we inspected the existing VLM test predictions image by image. We designed E12 after that look, so E12 selects nothing: all text lengths are run and reported on both sets. Second, the registered trained models used DeBERTa-v3 text features and COCO regions from Faster R-CNN. On 2026-11-27 we replaced them with E1–E7, which use SigLIP for text as well as images and Grounding DINO for regions, partly because our intermediate region model had scored below the same model without regions on the test set. The COCO models and a registered data ablation were therefore never run. An amendment maps each registered model to the one we ran by its configuration; we wrote it after the scores of E1–E7 were known, so it chooses no model by score. Analyses C1, C2 and C4 used only training and development data until the results were locked on 2026-12-03, and were then rerun with the test articles; the attention maps of Section 9.5 were drawn on test images before the lock and select nothing.

**Five changes to the proposal concern the models.**

- Regions are rectangular Grounding DINO boxes instead of SAM masks, because rectangular crops keep the scene context that SigLIP sees.
- The trained models read text with the SigLIP text encoder instead of DeBERTa-v3-large, so that image and text share one embedding space; the cost is a limit of 64 text tokens.
- The image encoder is frozen instead of fine-tuned: fine-tuning it on 437 images risked overfitting and exceeded our laptop and 8 GB GPU budget for multi-seed ablations.
- The Subtask 2 text encoder is also frozen; fine-tuning is used only for Subtask 1.
- Grad-CAM is replaced by attention maps (Section 9.5), which show where the model attends but are not explanations.

Three earlier changes were already in our intermediate report: Micro F1 is the primary metric, the course splits come from labeled training data, and Qwen2.5-VL replaces the proposed LLaVA-1.6 and Qwen2-VL.

## 8. Results

**8.1 Main results.** **The model our rule selects is not reliably better than always predicting the most frequent label (comparison 1), nor than Qwen on the image alone (comparison 2).** The rule selects E9, the combination of Qwen on the image alone with E4, because it has the highest development Micro F1 (0.578 ± 0.010 over seeds). On test it scores 0.443 (Table 4, Figure 2). That is 0.147 above predicting Political for every image, but the paired interval [−0.007, 0.303] includes zero; and it is 0.026 above Qwen on the image alone, with a paired interval of [−0.024, 0.080]. E9 also chooses its weight and threshold on the same 20 development images that then rank it, so its development score is optimistic. Adding the trained model to the zero-shot VLM therefore gives no gain that 40 test images can detect.

**The region hypothesis was not tested (comparison 3), and text did not detectably help the trained model (comparison 4).** The COCO models were not run after the redesign (Section 7), so comparison 3 has no result. E4 adds the first 64 tokens of the article to the whole-image model E2. It scores 0.041 higher on test, but the paired interval [−0.033, 0.122] includes zero, and on development the two are close (0.565 against 0.546). Both read only about the title and the lead sentence (Table 3), so this result does not say whether longer text would help.

<!-- table:main -->

^*Table 4. Development and test Micro F1, test Macro F1 and Hamming loss. Multi-seed models show the mean ± standard deviation over three seeds; test intervals are 95% article-level bootstrap intervals. The model selected by the pre-registered rule is in bold.*

![Main results|4.9](../results/figures/main_results_report.png)
^*Figure 2. Test Micro F1 with 95% article-level bootstrap intervals for one model per family. The intervals of all eight systems overlap; the model selected on the development set is highlighted.*

**8.2 Ablations of the trained model.** No component of the trained model gives a gain that holds on both development and test (Table 5). All differences here are exploratory, come from three seeds, and are smaller than the test intervals. Regions help the image-only model on test but not on development: E3 raises test Micro F1 over E2 from 0.389 to 0.446 but lowers development Micro F1 from 0.546 to 0.527. The two sets therefore disagree about the best trained model: development picks E4, while E3 is highest on test. In the full model, regions do not help, since E7 is below E4 on both sets. ASL is slightly above binary cross-entropy on test (E7 against E6) and nearly equal on development. Cross-attention fusion (E4) is above late fusion of the same features (E5) on both sets, and text alone (E1) is the weakest trained model. Seed variation is about as large as these effects: E2's test score has a standard deviation of 0.070 across seeds. None of the 21 runs collapsed to a constant output, as one Subtask 1 ASL run did.

<!-- table:ablation -->

^*Table 5. Trained models E1–E7: mean ± standard deviation over three seeds; test intervals as in Table 4.*

**8.3 Subtask 1.** Only the official starter model is well above the strongest trivial baseline on paragraphs. Always predicting None scores 0.239 on the 432 test paragraphs, because more than a quarter of them have no frame. The starter XLM-RoBERTa reaches 0.320, fine-tuned DeBERTa-v3 reaches 0.297 with binary cross-entropy and 0.278 with ASL, and TF-IDF with logistic regression reaches 0.253. The two neural models differ in training data (8,568 multilingual paragraphs, minus those with no frame, against 708 English ones) as well as in architecture, so the comparison isolates neither factor. ASL did not deliver the gain we proposed it for and was unstable: in one seed, training collapsed at epoch 3 to an output that barely depends on the input. The run kept no per-step losses or checkpoints, so we could not find the trigger and report it as unresolved.

## 9. Analysis

**9.1 How image frames relate to text frames (C1).** The image usually shows a subset of the article's frames, not different ones. Before the lock we compared each image's gold frames with the union of its paragraphs' gold frames over the 267 labeled training and development articles in all languages: in 69% every image frame is also a text frame, in 4% the two sets partly overlap, in 18% they share nothing, and in 9% the image has no frame. The 40 test articles, added after the lock, show the same pattern with more divergence (22 subset, 3 partial overlap, 10 nothing shared, 5 no frame), as do the English articles overall (26% share nothing). Because an article carries about five text frames and its image about one, copying the text frames finds most image frames but is mostly wrong: recall 0.787 and precision 0.162 on training and development, 0.698 and 0.147 on test, which is why the 2b baseline that copies gold text frames scores only 0.238.

**9.2 Why text makes the VLM worse, and whether length matters (C2, E12).** Text makes Qwen swap image frames for article frames, at every length. On the 40 test images the image-only prompt scores 0.417; adding the title gives 0.370, the title and the first 1,500 characters 0.333, and the full article 0.340 (Figure 3, left). The label-by-label difference shows why (Figure 3, right). With the title and 1,500 characters, Qwen adds 14 labels that the image-only prompt did not give: 9 are among the article's text frames and none is correct, and it drops 14 labels, 4 of which were correct. The title alone adds 10 labels (1 correct, 9 from the text) and the full article adds 12 (none correct, 8 from the text). The share of predicted labels that are text frames is 65% with the image alone and between 70% and 80% with text, close to the 70% of gold labels that are text frames; it reaches 94% when the prompt also contains the gold text frames, and that variant (2b) scores 0.340, so even the correct answer to Subtask 1 does not help. Truncation is not the cause: the 1,500-character prompt shows a median of 43% of a test article, and showing all of it does not recover the loss. The development set agrees in direction but is noisier: 7 labels added with 1,500 characters (1 correct, 4 from the text), and there the full-text prompt ties the image-only prompt (0.480 against 0.478). We did not test these differences for significance, and the intervals in Table 4 overlap.

![C2|5.4](../results/figures/c2.png)
^*Figure 3. Left: Qwen Micro F1 by the amount of text in the prompt (test with 95% intervals). Right: labels added and removed on test relative to the image-only prompt.*

**9.3 Per-frame performance (C3).** All systems recognize the two frequent frames and fail on the rare ones (Table 6). Political and Security and defense cover 23 of the 48 gold test labels, and E9, Qwen and E4 each reach an F1 between about two thirds and three quarters on them. Ten frames have at most three test images, and on Economic, Morality, Fairness and equality, and Policy none of the three systems gets a single label right. The clearest difference between systems is None. Qwen never answers None, in any of its six prompt variants, on any of our 60 development and test images, including the variant that defines None explicitly; its None F1 is therefore 0, while E4 reaches 0.236 and E9 0.211 on the 5 test images without a frame. With so few images per frame, one image moves a per-frame F1 by a third or more, so this table is descriptive.

<!-- table:per_label -->

^*Table 6. Test F1 per frame for frames with at least two test images (seed-averaged for E9 and E4).*

**9.4 Error analysis (C4).** The errors follow three patterns. First, text replaces a correct image frame with an article frame. Test image `EN_M_TRAIN_63` is labeled Political; Qwen answers Political from the image alone and Health and safety, one of the article's four text frames, as soon as it reads the title. The duplicated test photograph (`EN_M_TRAIN_4` and `EN_M_TRAIN_11`, Security and defense) is right from the image alone and gains Health and safety, a text frame of both articles, once Qwen reads the article. Second, Qwen cannot abstain and falls back on Quality of life: test images `EN_M_TRAIN_27` and `EN_M_TRAIN_34` have no frame, all six Qwen prompts answer Quality of life for both, and E4 abstains on the second in all three seeds. Over the test set, Qwen on the image alone predicts Quality of life for 12 images and is right for 2. Third, the combination trades abstentions: on `EN_M_TRAIN_92` (no frame) E9 abstains in all three seeds where Qwen answers Health and safety, but on `EN_M_TRAIN_73` (Health and safety) E9 abstains in two of three seeds where Qwen was right. Such gains and losses roughly cancel, which matches comparison 2. Rare frames fail the same way for every model: External regulation and reputation is mostly answered as Political.

**9.5 Regions and attention (C5).** Most regions are real detections: Grounding DINO fills 93.3% of the crop slots, and only 5 of 497 images fall back entirely on fixed crops (Section 6.4). In two test images, attention maps from E7 (seed 42) show text tokens spreading their weight over regions instead of collapsing on the whole image. On `EN_M_TRAIN_1`, the weight goes to the tower and flag crop (25.2%), the building facade (19.6%) and the skyline crop (25.0%); on `EN_M_TRAIN_13`, to the person and child (22.9%), the face (12.6%) and the background buildings (22.6%). These maps show where the model attends, not why it predicts a frame (Jain and Wallace, 2019), and since E7 is not better than E4, readable attention did not translate into accuracy.

**9.6 Splitting by article matters (C6).** Splitting paragraphs at random lets a model see other paragraphs of the same article, and this inflates its score. On the 617 non-test second-batch paragraphs, TF-IDF with logistic regression gets Micro F1 0.292 with random paragraph folds but 0.203 when whole articles are held out. Every split in this report is by article.

## 10. Limitations, Lessons and Conclusion

**Our evidence is thin in three ways.** First, selection is noisy: every trained model scores lower on test than on development, the two sets disagree about the best trained model, seeds differ by as much as the effects we study, and E9 tunes its weight and threshold on the same 20 images that rank it. Second, 40 test images give intervals as wide as the differences we hoped to detect, so no primary comparison is significant, and most frames have one to three test images. Third, the design changed along the way: the registered comparison against COCO regions was never run, the trained models were redesigned after we had seen intermediate test scores, and we read VLM test predictions once before the lock. In addition, model families differ in training data (437 English against 647 multilingual images), the trained models read only 64 text tokens, we tried a single None instruction for the VLM, and ASL was unstable on Subtask 1.

**The lessons are about context, simplicity and discipline.** The most surprising result was that more context hurt: the simplest strong system, a VLM looking at the image alone, was the hardest to beat, and every amount of article text made it worse, because the label belongs to the image and the text names four other plausible frames. The most successful part was the small fusion head on frozen SigLIP features: it trains on a laptop, scores within noise of a 7B-parameter VLM, and, unlike the VLM, answers None. The most disappointing part was the region idea: crops made attention inspectable but gave no gain that holds on both sets, and whether text-as-query avoids the VLM's text interference remains untested, because our trained models see only the title and the lead. Finally, fixing the rules in advance was worth its cost: without them, E3, the best-looking test number, would have been the tempting one to report.

**For image-level framing with a few hundred labeled images, our advice is to look at the image first.** A zero-shot VLM on the image alone and a 3M-parameter head on frozen features reach 0.417 and 0.430 test Micro F1, and their combination 0.443; with 40 test images, their intervals overlap almost entirely. The next steps are a larger labeled test set, longer text for the trained model, and the region comparison we registered but did not run.

## 11. Contributions

Our team has two members; the instructor approved a two-person team. **Leo Kao** built the PyTorch training pipeline and the unified SigLIP image and text features, the region-aware cross-attention model with ASL, the Grounding DINO region extraction (and the COCO regions of our intermediate model), experiments E1–E7, the region and attention analysis (C5), the architecture figure, and the final presentation slides. **En-Shuo Zhang** built the data preprocessing and splits, the baselines (logistic regression, late fusion with Leo, Subtask 1 models), the VLM pipeline with its prompt and text-length variants (E10, E12), the shared evaluation layer with the pre-registered rules and bootstrap intervals, the combination (E9), analyses C1–C4 and C6, and the report tooling. Both wrote the report and presented the work.

## References

- A. Arora et al. Multi-modal framing analysis of news. In *Proc. of EMNLP*, 2025.
- J. Bai et al. Qwen2.5-VL technical report. arXiv:2502.13923, 2025.
- T. Berg-Kirkpatrick, D. Burkett, and D. Klein. An empirical investigation of statistical significance in NLP. In *Proc. of EMNLP-CoNLL*, 2012.
- D. Card et al. The Media Frames Corpus: Annotations of frames across issues. In *Proc. of ACL*, 2015.
- P. He, J. Gao, and W. Chen. DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. In *Proc. of ICLR*, 2023.
- S. Jain and B. C. Wallace. Attention is not explanation. In *Proc. of NAACL-HLT*, 2019.
- S. Liu et al. Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection. In *Proc. of ECCV*, 2024.
- J. Piskorski et al. SemEval-2023 Task 3: Detecting the category, the framing, and the persuasion techniques in online news in a multi-lingual setup. In *Proc. of SemEval*, 2023.
- S. Ren, K. He, R. Girshick, and J. Sun. Faster R-CNN: Towards real-time object detection with region proposal networks. In *Proc. of NeurIPS*, 2015.
- T. Ridnik et al. Asymmetric loss for multi-label classification. In *Proc. of ICCV*, 2021.
- A. Vaswani et al. Attention is all you need. In *Proc. of NeurIPS*, 2017.
- X. Zhai et al. Sigmoid loss for language image pre-training. In *Proc. of ICCV*, 2023.
