# Seeing the Frame: Image-Level Framing in News (SemEval-2027 Task 9)
^**CS 5134/6034 Natural Language Processing, Fall 2026. Team FrameVision (Team 1)**
^Leo Kao (kaoch@mail.uc.edu), En-Shuo Zhang (zhangeo@mail.uc.edu), University of Cincinnati

<!--
DRAFT, 2026-11-26; updated 2026-11-28 for Leo's SigLIP + Grounding DINO suite (E1–E7, his numbering). Markers:
  [[TBD: ...]]  waits for the locked results (results/LOCKED, plan Task 12) or a team decision.
  [[LEO: ...]]  Leo writes or confirms this part.
  The table:main and table:ablation markers are filled by report/build_tables.py from results/subtask2_final.json.
Every 0.xxx number must come from a results JSON (report/check_numbers.py). Do not type numbers by hand.
Writing rule (instructor comment 3): paragraphs, conclusion first; at most 3 bulleted lists in the whole report.
-->

## 1. Introduction

**Framing is a choice about which side of an issue to show, and news photographs make that choice too.** A report on a border crossing can be about security, about the economy or about human suffering, depending on what it emphasizes. Computational work on framing has mostly studied text (Card et al., 2015; Piskorski et al., 2023), but editors also choose a photograph, and readers often see it first. SemEval-2027 Task 9 asks which of 14 generic frames a news *image* conveys. We work on its Subtask 2 in English: given an article and its photograph, predict the image's frames, either without the article's gold text frames (2a) or with them (2b).

**Four observations shaped our system, and we treat the last two as hypotheses to test.** First (M1), the image is not a copy of the text. In the labeled training and development articles, an article's paragraphs carry about five frames on average while its image carries about one, and copying the text frames onto the image reaches recall 0.787 but precision only 0.162 (Section 9.1). A model must therefore look at the image, and the text can only serve as context. Second (M2), the data is small: a few hundred labeled training images, 20 development images and 40 test images. We therefore start from trivial baselines, frozen encoders and a zero-shot vision-language model (VLM), and we attach a confidence interval to every comparison. Third (M3), framing cues are often local, such as a protest sign, a police badge, a hospital bed or a flag, and a single vector for the whole image may dilute them. We therefore add image regions and let the text act as the query in cross-attention, so that the article decides *where to look* instead of injecting its frames directly. Fourth (M4), the labels are sparse, since most images have a single frame out of 15 possible labels, so we train with Asymmetric Loss (ASL). Experiments E2–E7 test M3 and M4 (Section 8.2).

**This report makes three contributions, summarized as key ideas in Section 2.** [[TBD after K1–K3 are final: one sentence per key idea with the headline result: the rule selects E9 (Qwen + E4), which is not significantly better than the most frequent label or Qwen image only; text did not detectably help the trained model; the registered region comparison was not run.]]

## 2. Our Key Ideas

**K1. The image picks one of the article's frames, and showing a VLM more text pulls it toward the article.** [[TBD after lock; En-Shuo + Leo agree on wording.]] Draft: In 69% of labeled articles every image frame is also one of the article's text frames, and in another 18% the image shares none of them (Section 9.1). The difficulty is therefore not that images and text disagree, but that the image *selects* one or two of the article's five frames. When we give Qwen2.5-VL the article, half or more of the labels it adds are text frames and few of them are correct (Section 9.2), whether it reads the title, the first 1,500 characters or the full text.

**K2. Open-vocabulary regions from a frame-neutral prompt, with text as the attention query.** Our lightweight fusion architecture pairs frozen SigLIP vision and text encoders with open-vocabulary crops from Grounding DINO tiny prompted only with neutral physical nouns (`person, crowd, face, sign, text, building, vehicle, object`)—excluding all framing-category words so detections decompose visual scenes without injecting label priors—and lets lead text tokens query visual regions via 8-head cross-attention trained with Asymmetric Loss. Adding Grounding DINO regions raises vision-only test Micro F1 from 0.389 (E2) to 0.446 (E3, exploratory), though it lowers full cross-modal fusion slightly from 0.430 (E4) to 0.422 (E7, exploratory); adding text via cross-attention (E4 vs. E2, primary comparison 4: +0.041, 95% CI [−0.033, 0.122]) is positive on average but not statistically significant, and the registered comparison against COCO regions (comparison 3) was not run.

**K3. With 20 development and 40 test images, evaluation discipline decides what we can claim.** Draft: We split by article and show that a paragraph-level split inflates a text baseline's Micro F1 from 0.203 to 0.292 (Section 9.6). We fixed the model-selection rule and four primary comparisons before running any new experiment, we disclose the two later decisions that test results influenced (Section 7), and we report a bootstrap interval for every number. [[TBD, En-Shuo + Leo agree on wording: the consequence in one sentence. The rule picks E9, whose test interval against both the most frequent label and Qwen image only includes zero, and the trained model that is best on test (E3) is not the one development picks.]]

## 3. Task and Data

**Each example is a news article with one photograph, and the target is the set of frames the photograph conveys.** The 14 frames are the generic framing dimensions of Card et al. (2015), such as Economic, Security and defense, Health and safety, Quality of life and Political; an image with no frame is labeled None, which the official scorer treats as a 15th label. The official metric is multi-label Micro F1, which pools true and false positives over all labels; we also report Macro F1 and Hamming loss. Subtask 1, the text side of the task, labels each paragraph with the same frames; we include it as a secondary result (Section 8.3).

**A trial example shows why copying text frames is not enough.** Article `EN_TRIAL_5` has the gold text frames Legality, Policy, Crime, Security and Health, but its image is labeled only Public opinion. [[TBD: optional figure with this image and both label sets, if space allows.]]

**We hold out our course development and test sets from the labeled English training release, because the official development set has no labels.** The second-batch English data has 97 labeled articles, each with one image. Table 1 shows how we use it. The split shuffles article IDs with a fixed seed and never reads labels; the 5 public trial articles are forced into training because we had scored them in earlier work, and articles that share an image or a text stay on the same side. No paragraph, article or image is an exact copy across training and development or test; we did not check for paraphrases, translations or cropped images. One test image counts twice: `EN_M_TRAIN_4` and `EN_M_TRAIN_11` share a photograph and the same gold label, and both are in our test set. The organizers' revised release later dropped `EN_M_TRAIN_4`; every number in this report uses the original 40 test images.

| Part | Subtask 2 (images) | Subtask 1 (paragraphs) |
|---|---|---|
| Train | 437 English (37 second-batch + 400 first-batch); Image LR also uses 100 BG, 105 PT, 5 RU = 647 | 708 English (456 from the 37 articles + 252 SemEval-2023); the starter model uses the 8,568 multilingual paragraphs, minus those with no frame |
| Course dev | 20 images | 161 paragraphs in 20 articles |
| Course test | 40 images | 432 paragraphs in 40 articles (123 None) |

^*Table 1. Data used. Training sets differ by model family: the trained models E1–E7 use the 437 English images, Image LR the 647. Section 6 describes each model.*

**The models never saw the course test set during training or selection.** Thresholds, epochs, the combination weight and prompt versions were chosen on the development set only. The baselines' test scores were already published in our intermediate report; Section 7 describes the rules we fixed before every new experiment and the one time we looked at test predictions early.

## 4. Related Work

**Framing detection began as a text problem.** Card et al. (2015) defined 15 general-purpose framing dimensions and annotated U.S. news articles with them; the task's 14 frames come from this scheme. SemEval-2023 Task 3 (Piskorski et al., 2023) asked systems to find these frames in news articles in nine languages, again from text alone. Our Subtask 1 baselines and part of our Subtask 1 training data come from this line of work.

**Multimodal framing is newer, and the closest work uses large models as annotators rather than as evaluated classifiers.** Arora et al. (2025) prompt large language and vision-language models with frame definitions to label both the text and the images of news at scale, and compare the frames the two modalities use. We adapt their idea of definition-based prompts with structured output for our zero-shot VLM, but we measure it against human gold labels on a held-out set, and we compare it with supervised models.

**Our trained models combine standard components.** SigLIP (Zhai et al., 2023) provides frozen image and text features for the trained models, and DeBERTa-v3 (He et al., 2023) provides the text features of our baselines and Subtask 1 models; Qwen2.5-VL (Bai et al., 2025) is our zero-shot VLM. Asymmetric Loss (Ridnik et al., 2021) down-weights the many easy negative labels in sparse multi-label problems. For regions, our intermediate model used Faster R-CNN (Ren et al., 2015), which detects a fixed list of everyday COCO object classes. Grounding DINO (Liu et al., 2024) instead detects boxes for free-text phrases, so it can find things outside that list, such as signs, crowds and printed text. Our text-to-vision fusion layer uses standard scaled dot-product multi-head cross-attention (Vaswani et al., 2017) rather than a custom multimodal transformer.

**Small test sets need significance testing that respects how the data was sampled.** We follow the paired bootstrap recommended for NLP comparisons (Berg-Kirkpatrick et al., 2012), but resample whole articles, because the paragraphs and image of one article are not independent.

## 5. Resources

| Resource | Use | URL |
|---|---|---|
| Task data, starter kit, official scorers | Data, Subtask 1 starter, scoring | https://propaganda.math.unipd.it/semeval2027task9/ |
| mm-framing-baselines | Source of first-batch images | https://github.com/YovaKem/mm-framing-baselines |
| PyTorch 2.11 / 2.15 | Training (2.11 baselines, 2.15 trained) | https://pytorch.org |
| Transformers 5.22 / 5.22.1 | Model loading | https://github.com/huggingface/transformers |
| scikit-learn 1.9 | Logistic regression, TF-IDF | https://scikit-learn.org |
| SigLIP base-patch16-224 | Image encoder (Image LR, E2–E7); text encoder (E1, E4–E7) | https://huggingface.co/google/siglip-base-patch16-224 |
| DeBERTa-v3-large | Text encoder (baselines, Subtask 1) | https://huggingface.co/microsoft/deberta-v3-large |
| XLM-RoBERTa base | Subtask 1 starter | https://huggingface.co/FacebookAI/xlm-roberta-base |
| Grounding DINO tiny | Open-vocabulary regions (E3, E6, E7) | https://huggingface.co/IDEA-Research/grounding-dino-tiny |
| Qwen2.5-VL 7B via Ollama | Zero-shot VLM | https://ollama.com/library/qwen2.5vl |

^*Table 2. External resources.*

## 6. Methods

**6.1 Baselines.** Three trivial baselines set the floor: random labels drawn from training frequencies (averaged over 1,000 draws, reference only), always predicting the most frequent training label (Political), and, for 2b, copying the gold text frames. Image LR trains one-vs-rest logistic regression on frozen SigLIP image embeddings. Text LR does the same on the mean of an article's frozen DeBERTa-v3-large paragraph vectors. Late fusion averages the image and text probabilities; for 2b it also averages a logistic regression on the gold text frames. Each thresholded model picks its threshold on the development set.

**6.2 Zero-shot VLM.** We run Qwen2.5-VL 7B locally with temperature 0. The prompt lists the 14 frame definitions, asks for the frames conveyed by the *image itself*, and requires a JSON answer; no reply failed to parse. Six prompt variants differ only in what they add: the image alone; the image alone with an explicit None option and its definition (E10, chosen on the development set before any test query); the image with the article title (E12a); with the title and the first 1,500 characters (2a); with the full article (E12b); and with the title, the first 1,500 characters and the gold text frames (2b). The context window is 8,192 tokens, and the longest full-text prompt fits within it, so no prompt was silently cut.

**6.3 Region-aware fusion model.** Cached frozen `SigLIP base-patch16-224` encoders embed the full RGB image and up to 3 localized crops into visual tokens `(4, 768)` and the first 64 lowercased article tokens into text sequence tokens `(64, 768)`, counting real unpadded tokens because SigLIP shares its padding and EOS token ID. As shown in the architecture diagram below, two trainable linear layers project both modalities to 512 dimensions, where 8-head cross-attention uses text queries `Q` over visual keys and values `K, V`, followed by residual LayerNorm, a feed-forward network (`512` to `1024` to `512`, GELU, dropout `10%`), masked mean pooling over active text tokens, and a `512`-`256`-`14` MLP (`3.03M` trainable parameters). Models train for 15 epochs with AdamW (`lr = 1e-4`), CosineAnnealingLR, and Asymmetric Loss (`gamma_neg = 4`, `gamma_pos = 1`, clip `m = 0.05`); at inference, predictions with all 14 probabilities below the dev-selected threshold abstain as `None`. Seven variants isolate each choice: `E1` (text-only), `E2` (global image), `E3` (global + regions with self-attention), `E4` (global + text cross-attention), `E5` (exploratory probability averaging of `E1` and `E2`), `E6` (full region cross-attention with BCE), and `E7` (full region cross-attention with ASL).

![Architecture](../assets/architecture.png)
^*Architecture diagram. Stage 2 cross-modal attention head (3.03M trainable parameters) over cached SigLIP tokens, trained with Asymmetric Loss.*

**6.4 Open-vocabulary regions.** `Grounding DINO tiny` (`IDEA-Research/grounding-dino-tiny`) runs offline with a single frame-neutral prompt `"person. crowd. face. sign. text. building. vehicle. object."` at box and text thresholds `0.25`. Candidates are sorted by confidence score and box area descending and filtered with `70%` pairwise IoU deduplication to select `top_k = 3` distinct natural RGB crops, preserving surrounding scene context instead of foreground masking. If fewer than 3 detections survive, missing slots fall back deterministically to six fixed focal regions (center, upper, left, right, lower, and full image); across all 497 English images, `1,391` of `1,491` crop slots (`93.3%`) are real Grounding DINO detections and only `5` images (`1.0%`) yield zero detections.

**6.5 Combination with the VLM (E9).** E9 tests whether the VLM and the best trained model make different mistakes. For each image, the score of a label is α times the VLM's 0/1 decision plus (1 − α) times the trained model's probability; a label is predicted when the score passes a threshold. We choose α from {0.25, 0.5, 0.75} and the threshold from 0.05 to 0.95 in steps of 0.05 on the development set, separately for each of the trained model's three seeds, and break ties toward the smaller α and then the smaller threshold. As an exploratory check we ran the same procedure with Image LR in place of a trained model; the development set chose a setting that reproduces Qwen image only exactly, so Image LR added nothing there. For E9 itself, with E4 as the best trained model, the development set chose the smallest VLM weight, α = 0.25, for all three seeds; Section 8.1 reports the result.

**Models read different amounts of the article, which matters for the question of why text hurts.** Table 3 lists what each model sees.

| Model | Text it reads |
|---|---|
| Qwen 2a, 2b | Title + first 1,500 characters (2b also gets the gold text frames) |
| Qwen E12a / E12b | Title only / full article |
| Text LR, late fusion | Full article, each paragraph encoded separately, then averaged |
| E1, E4–E7 | First 64 SigLIP tokens of the lowercased article, which starts with the title (about the title and the lead sentence) |

^*Table 3. Text input per model.*

## 7. Experimental Setup

**All models are scored by the unmodified official scorer through one shared evaluation layer.** Every model writes its development and test predictions in the official file format, and the evaluation code calls the official Subtask 2 scorer on them; our own metric code must agree with the scorer, or the run stops. This layer reproduces every Subtask 2 number of our intermediate report. Trained models run with seeds 13, 42 and 2026 and are reported as the mean over seeds; the baselines and the VLM (temperature 0) run once. An earlier number in our repository README (Micro F1 0.4421 for an intermediate fusion model) came from a single early checkpoint scored with a re-implemented 14-class metric before the 3-seed sweep (mean 0.417) and unified official-scorer harness were adopted, and is withdrawn.

**Confidence intervals resample whole articles.** We draw 2,000 bootstrap samples of test articles with a fixed seed. For a multi-seed model, each sample scores every seed and averages them, so the interval reflects both the test sample and seed variation. A paired comparison scores both models on the same samples and reports the 95% interval of the difference.

**We fixed the selection rule and the main comparisons before running any new experiment.** The rule and the comparisons were committed to the repository before any final-report experiment ran. The best model is the one with the highest development Micro F1 (seed-averaged), with ties going to the simpler model; the E12 text-length variants are candidates like every other model. A first amendment, committed before those models ran, makes models added after registration exploratory: they are reported but cannot become the best model. Four comparisons are primary, named here with the trained models we actually ran (see the next paragraph):

1. the best model against always predicting the most frequent label;
2. the best model against Qwen image only;
3. Grounding DINO against COCO regions in the full model (the core hypothesis), which could not be computed because the COCO models were not run;
4. E4 against E2, whether text helps the trained model.

All other comparisons are exploratory and not corrected for multiple testing.

**Test results influenced two later decisions, and we disclose both.** First, on 2026-11-10, to answer the instructor's question on why text hurts the VLM, we inspected the existing VLM test predictions image by image before our results were locked. We designed E12 after that look, so E12 selects nothing: all three text lengths are run and reported on both sets. Second, the registered trained models used DeBERTa-v3 text features and COCO regions from Faster R-CNN. On 2026-11-27 we replaced them with the suite E1–E7, which uses SigLIP for text as well as images and Grounding DINO for regions, partly because our intermediate region model had scored below the same model without regions on the test set. The COCO models were therefore never run, and neither was the registered data ablation E11. A second amendment maps each registered model to the one we ran by its configuration. We wrote it after the development and test scores of E1–E7 were known, so it chooses no model by score, and it makes the unregistered late-fusion model E5 exploratory. Analyses C1, C2 and C4 otherwise used only training and development data until the results were locked on [[TBD: lock date]].

**Five changes to the proposal concern the models.**

- Regions are rectangular Grounding DINO boxes instead of SAM masks, because rectangular crops keep the scene context that SigLIP sees; the intermediate COCO regions were dropped because COCO classes miss signs, crowds and printed text.
- The trained models read text with the SigLIP text encoder instead of DeBERTa-v3-large, so that image and text features share one embedding space instead of two that 437 training images would have to align; the cost is a limit of 64 text tokens.
- The image encoder is frozen: fine-tuning 200M+ vision and text parameters on 437 English images risks overfitting and exceeded our local Apple M1 (MPS) and 8 GB GPU budget for multi-seed ablations, so Image LR and E2–E7 train only lightweight heads atop cached frozen SigLIP features.
- The Subtask 2 text encoder is frozen (Text LR, E1 and E4–E7); fine-tuning is used only for Subtask 1.
- Grad-CAM is replaced by attention maps (Section 9.5), which show where the model attends but are not explanations.

Three earlier changes concern the evaluation and were already reported in our intermediate report: Micro F1 is the primary metric, the course splits come from labeled training data, and Qwen2.5-VL replaces the proposed LLaVA-1.6 and Qwen2-VL.

## 8. Results

**8.1 Main results.** **The model our rule selects is not reliably better than always predicting the most frequent label (comparison 1).** The rule selects E9, the combination of Qwen image only with E4, because it has the highest development Micro F1 (0.578 ± 0.010 over seeds). On test it scores 0.443, which is 0.147 above predicting Political for every image, but the paired interval [−0.007, 0.303] includes zero. E9 chooses its weight and threshold on the same 20 development images that then rank it, so its development score is optimistic.

**Nor is it distinguishable from Qwen on the image alone (comparison 2).** E9 is 0.026 above Qwen image only on test, with a paired interval of [−0.024, 0.080]. Adding the trained model to the zero-shot VLM therefore gives no gain we can detect with 40 test images.

**The core region hypothesis was not tested (comparison 3).** We registered a comparison between Grounding DINO and COCO regions in the full model, but the COCO models were not run after the redesign (Section 7), so this comparison has no result. Section 8.2 reports what the regions we did run change, as exploratory results.

**Adding the article's text did not detectably help the trained model (comparison 4).** E4 adds the first 64 tokens of the article to the whole-image model E2 through cross-attention. It scores 0.041 higher on test, but the paired interval [−0.033, 0.122] includes zero, and on development the two are close (0.565 against 0.546). Both models read only about the title and the lead sentence (Table 3), so this result does not say whether longer text would help.

<!-- table:main -->

^*Table 4. Development and test Micro F1 for every baseline and the best trained model; test Macro F1 and Hamming loss. Multi-seed models show the mean ± standard deviation over seeds 13, 42 and 2026; test intervals are 95% article-level bootstrap intervals. The best model under the pre-registered rule is in bold.*

![Main results](../results/figures/main_results.png)
^*Figure 1. Test Micro F1 with 95% article-level bootstrap intervals. The model selected on the development set is highlighted.*

**8.2 Ablations of the trained model.** No component of the trained model gives a gain that holds on both development and test. All differences in this section are exploratory, come from three seeds, and are smaller than the test intervals. Regions help the image-only model on test but not on development: adding Grounding DINO regions to E2, which gives E3, raises test Micro F1 from 0.389 to 0.446 but lowers development Micro F1 from 0.546 to 0.527. The two sets therefore disagree about the best trained model: development picks E4, while E3 is highest on test. In the full model, regions do not help, since E7 is below E4, which has no regions, on both sets. Asymmetric Loss is slightly above binary cross-entropy on test (E7 against E6), and the two are nearly equal on development. Cross-attention fusion (E4) is above late fusion of the same features (E5, exploratory) on both sets, and text alone (E1) is the weakest trained model. Seed variation is about as large as these effects: across seeds, E2's test score has a standard deviation of 0.070; unlike Subtask 1 ASL, all seven SigLIP experiments converged cleanly across all three seeds on cached features.

<!-- table:ablation -->

^*Table 5. Trained models E1–E7: mean ± standard deviation over seeds 13, 42 and 2026 (population standard deviation; the ablation notes in our repository use the sample standard deviation, so their ± values are larger). Test intervals are as in Table 4.*

**8.3 Subtask 1.** Only the official starter model clearly beats the strongest trivial baseline on paragraphs. Always predicting None scores 0.239 on the 432 test paragraphs, because more than a quarter of them have no frame. The starter XLM-RoBERTa reaches 0.320, fine-tuned DeBERTa-v3 reaches 0.297 with binary cross-entropy and 0.278 with ASL, and TF-IDF with logistic regression reaches 0.253. The development set selects DeBERTa-v3 with cross-entropy (0.356 on development), not the starter, but the two differ in training data (8,568 multilingual paragraphs, minus those with no frame, against 708 English ones) as well as in architecture, so the comparison does not isolate either factor. ASL did not deliver the gain we proposed it for and was unstable: in one seed, training collapsed at epoch 3 to an output that barely depends on the input, so that every threshold did worse than predicting None everywhere. We could not find the trigger because the run kept no per-step losses, gradient norms or checkpoints, and we report it as unresolved. [[TBD: paired intervals against Always None, if space allows.]]

## 9. Analysis

**9.1 How image frames relate to text frames (C1).** The image usually shows a subset of the article's frames rather than different ones. Over the 267 labeled articles with paragraph frames in training and development, all languages, we compare each image's frames with the union of its paragraphs' frames. In 69% of articles every image frame is also a text frame, in 4% the two sets partly overlap, in 18% they share nothing, and in 9% the image has no frame. Because an article carries about five text frames and its image about one, copying the text frames finds most image frames (recall 0.787) but is mostly wrong (precision 0.162). English articles alone show the same pattern with more divergence (26% share nothing). Figure 2 shows which image frames appear given each text frame. [[TBD after lock: add the test articles to the counts and the figure.]]

![C1 heatmap](../results/figures/c1_heatmap.png)
^*Figure 2. P(image frame | text frame) over labeled articles.*

**9.2 Why text makes the VLM worse, and whether length matters (C2, E12).** Text makes Qwen add labels that are article frames but not image frames. On the development set, the image-only prompt predicts 1.2 labels per image; with the title and first 1,500 characters it predicts 1.4, and of the 7 labels it adds, 4 are text frames and only 1 is correct, while it drops 3 labels, 1 of which was correct. Reading the full article instead adds 8 labels (2 correct, 4 from the text frames), and the title alone adds 10 (1 correct, 7 from the text frames). With the gold text frames in the prompt (2b), 88% of its labels are text frames. The truncated 2a prompt sees a median of 59% of an article (95% of development articles are longer than 1,500 characters), so the effect is not caused by truncation alone: every length moves the prediction toward the article. [[TBD after lock: replace with development and test numbers from results/c2_vlm_text.json, and add the E12 test scores from the main table. Cite Figure 3.]]

![C2](../results/figures/c2.png)
^*Figure 3. Left: Qwen Micro F1 by text length. Right: labels added and removed relative to image only.*

**9.3 Per-frame performance (C3).** [[TBD after lock: per-label F1 with support for the best model, Qwen image only and E2; rare frames and None.]]

**9.4 Error analysis (C4).** [[TBD after lock: about 8 cases from development and test.]] Draft from the development cases: both Qwen prompts never answer None, so the two development images without a frame are always wrong; text adds plausible article topics to images that show something narrower (an image labeled Political gains Cultural identity, Health and Public opinion when Qwen reads the full article); and Quality of life and Health and safety are often confused. The full-text prompt also fixes two development images that image only gets wrong and breaks one, so the two end up almost tied on development.

**9.5 Regions and attention (C5).** Grounding DINO fills `1,391` of `1,491` crop slots (`93.3%`) across all 497 English images with real detections, leaving `100` slots (`6.7%`) to deterministic focal crops and only `5` images (`1.0%`) with zero detections. Qualitative test-set overlays from `E7` (seed 42, `reports/figures_gdino_siglip/`) show token-to-region alignment: on `EN_M_TRAIN_1`, cross-attention weight concentrates on the tower/flag crop (`25.2%`), building facade (`19.6%`), and skyline crop (`25.0%`), whereas on `EN_M_TRAIN_13` it separates the person/child (`22.9%`), face (`12.6%`), and background buildings (`22.6%`). Following Jain and Wallace (2019), we emphasize that cross-attention weights illustrate alignment rather than causal explanation, and keyword bar labels approximate SigLIP subword tokens by space-split words.

**9.6 Splitting by article matters (C6).** Splitting paragraphs at random lets a model see other paragraphs of the same article, and this inflates its score. On the 617 non-test second-batch paragraphs, TF-IDF with logistic regression gets Micro F1 0.292 with random paragraph folds but 0.203 when whole articles are held out (one run each). Every split in this report is by article.

## 10. Limitations, Lessons and Conclusion

[[TBD after lock; written by both.]] Draft points, to become two or three paragraphs:
the 20-image development set makes selection noisy: every trained model scores lower on test than on development, development and test disagree about the best trained model (E4 against E3), and the selected E9 tunes its weight and threshold on the same development images; 40 test images give intervals about as wide as the differences we hoped to detect; the core region hypothesis (Grounding DINO against COCO regions) was not tested, and the trained models were redesigned after we had seen intermediate test scores; model families were trained on different data (437 English against 647 multilingual images); the trained models read only 64 text tokens; the VLM never predicts None; ASL was unstable on Subtask 1; and we read VLM test predictions once before locking. Lessons: the simplest strong baseline (Qwen on the image alone) was the hardest to beat; more text is not more signal when the label belongs to the image; fixing the rules in advance kept us from picking the best-looking test number. For the region-aware model, frame-neutral open-vocabulary crops improve test localization over global pooling on vision alone (`E3` vs. `E2`), frozen unified SigLIP features prevent 437-sample overfitting while supporting `None` abstention via dev thresholds, and text-to-vision cross-attention avoids the severe text-interference drop seen in zero-shot VLMs.

## 11. Contributions

Our team has two members; the instructor approved a two-person team. **Leo Kao** built the PyTorch training pipeline and the unified SigLIP image and text features, the region-aware cross-attention model with ASL, the Grounding DINO region extraction (and the COCO regions of our intermediate model), experiments E1–E7, the region and attention analysis (C5), the architecture figure, and the final presentation slides. **En-Shuo Zhang** built the data preprocessing and splits, the baselines (logistic regression, late fusion with Leo, Subtask 1 models), the VLM pipeline with its prompt and text-length variants (E10, E12), the shared evaluation layer with the pre-registered rules and bootstrap intervals, the combination (E9), analyses C1–C4 and C6, and the report tooling.

## References

- A. Arora, S. Yadav, M. Antoniak, S. Belongie, and I. Augenstein. Multi-modal framing analysis of news. In *Proc. of EMNLP*, pages 31531–31553, 2025.
- J. Bai et al. Qwen2.5-VL technical report. arXiv:2502.13923, 2025.
- T. Berg-Kirkpatrick, D. Burkett, and D. Klein. An empirical investigation of statistical significance in NLP. In *Proc. of EMNLP-CoNLL*, 2012.
- D. Card, A. E. Boydstun, J. H. Gross, P. Resnik, and N. A. Smith. The Media Frames Corpus: Annotations of frames across issues. In *Proc. of ACL*, 2015.
- P. He, J. Gao, and W. Chen. DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. In *Proc. of ICLR*, 2023.
- S. Jain and B. C. Wallace. Attention is not explanation. In *Proc. of NAACL-HLT*, 2019.
- S. Liu et al. Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection. In *Proc. of ECCV*, 2024.
- J. Piskorski, N. Stefanovitch, G. Da San Martino, and P. Nakov. SemEval-2023 Task 3: Detecting the category, the framing, and the persuasion techniques in online news in a multi-lingual setup. In *Proc. of SemEval*, 2023.
- S. Ren, K. He, R. Girshick, and J. Sun. Faster R-CNN: Towards real-time object detection with region proposal networks. In *Proc. of NeurIPS*, 2015.
- T. Ridnik et al. Asymmetric loss for multi-label classification. In *Proc. of ICCV*, 2021.
- A. Vaswani et al. Attention is all you need. In *Proc. of NeurIPS*, 2017.
- X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer. Sigmoid loss for language image pre-training. In *Proc. of ICCV*, 2023.
