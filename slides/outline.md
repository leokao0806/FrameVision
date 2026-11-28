# 期末簡報大綱（Task 14 Step 1）

簡報本體在 Claude 簡報頁面（En-Shuo 的帳號，可下載 PDF／PPTX），這份是對照用的大綱。
圖由 `python -m slides.make_figures` 從 `results/subtask2_final.json` 產生，輸出到 `slides/figures/`。
投影片上每個 0.xxx 數字都用 `report/check_numbers.py` 的 `find_unbacked_numbers` 對過結果 JSON（2026-11-28）。

| # | 標題 | 一句重點 | 圖 | 主講 |
|---|---|---|---|---|
| 1 | Seeing the Frame | 隊名、成員；Team number 待補 | — | 兩人 |
| 2 | Which frame does this photo convey? | 請台下猜 EN_TRIAL_5 照片的 frame | `slides/figures/trial5_hook.jpg`（一張標語打馬賽克） | En-Shuo |
| 3 | The article has five frames; the photo has one | 文字是法律相關的 5 個 frame，照片是 Public opinion | 同上 | En-Shuo |
| 4 | Fourteen generic frames, plus None | 14 個 frame 加 None | — | En-Shuo |
| 5 | Subtask 2: predict the frames of the photo | 輸入輸出、2a／2b、Micro F1 | — | En-Shuo |
| 6 | Small data, split by article | 437／20／40；洩漏 0.292 → 0.203（C6） | — | En-Shuo |
| 7 | The photo picks one of the article’s frames | C1：約 5 vs 約 1、69%／18%、recall 0.787／precision 0.162 | — | En-Shuo |
| 8 | What we built on | Resources 表附 URL | — | En-Shuo |
| 9 | Four kinds of models, one official scorer | 方法對照表（輸入、是否訓練、dev 上選什麼、角色） | — | En-Shuo |
| 10 | Rules fixed before the experiments | 預先註冊的選擇規則、dev 上搜尋的範圍、兩項揭露 | — | En-Shuo |
| 11 | E9 adds Qwen’s votes to E4’s probabilities | 最佳模型 E9：dev 0.578、test 0.443 | 流程方塊 | En-Shuo |
| 12 | E1–E7: the article’s text decides where to look | 架構（Leo 確認或換成他的架構圖） | 流程方塊 | Leo |
| 13 | Where the trained model attends | C5 attention 範例 | `reports/figures_gdino_siglip/EN_M_TRAIN_2_attention.png` | Leo |
| 14 | Gains over the baselines are within the noise | 主要比較 1、2 都不顯著 | `slides/figures/main_results.png` | En-Shuo |
| 15 | Regions and text give no gain on both sets | 消融；比較 3 沒跑、比較 4 不顯著 | `slides/figures/ablation.png` | Leo |
| 16 | More article text pulls Qwen toward the article’s frames | C2／E12：任何長度的文字都讓 Qwen 偏向文章 | `slides/figures/text_length.png` | En-Shuo |
| 17 | Rare frames and None are where models fail | 各 frame 的 F1 | `slides/figures/per_frame.png` | En-Shuo |
| 18 | Three kinds of mistakes | C4（目前是 dev 案例，鎖定後補 test 案例圖） | — | Leo |
| 19 | What we would tell the next team | Lessons（左標題、右一句） | — | 兩人 |
| 20 | What our numbers cannot show | Limitations | — | 兩人 |
| 21 | Who did what | 分工、Q&A | — | 兩人 |
| 備用 | Micro F1 of every model／Settings／Subtask 1 | 完整結果表（由 JSON 產生）、超參數、Subtask 1 | — | — |

## 待補（簡報上以黃色 [Leo] 標示）

- 第 1 頁 Team number。
- 第 12 頁：Leo 確認元件名稱，或換成他的架構圖。
- 第 13 頁：再加一到兩個例子，以及 Grounding DINO 退回固定裁切的比例。
- 第 15 頁：Leo 檢查措辭。
- 第 18 頁：鎖定後補兩三個 test 案例的照片。
- 第 19 頁：Leo 的一條 lesson。
