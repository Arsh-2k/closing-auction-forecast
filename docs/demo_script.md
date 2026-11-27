# Demo Video Script (about 5 minutes)

Milestone 3, CSET211 Statistical Machine Learning, Arshpreet Singh (S25CSEU0980)

Record the screen and the voice separately. The left column says what to show, the right column what to say.
Times are a guide, so it does not matter if a part runs a few seconds long or short.

## Before you record

1. Open a terminal in `Phase3_ClosingAuction` and activate the environment.
2. Start the dashboard: `streamlit run app/streamlit_app.py`. Keep the browser full screen at 100% zoom.
3. Open these in separate windows: the GitHub repo page, `run_log.txt`, `test_log.txt`, and the notebook in VS Code (scrolled to the top).
4. Close notifications and other tabs.

## Script

| Time | On screen | Say |
|---|---|---|
| 0:00-0:25 | Slide 1 of the deck (title) | "Hello, I am Arshpreet Singh. This is my Milestone 3 demo for 60-second relative price forecasting in the NASDAQ closing auction. The model predicts whether a stock will beat or lag the market over the next minute, which a market maker can use to skew its quotes." |
| 0:25-0:55 | GitHub repo page; scroll the README and the folders | "Everything is in this public repository: the source code in `src`, the dashboard in `app`, the notebook, tests and the result files. The Kaggle data itself is not committed because of the competition rules; the README explains how to get it from Kaggle." |
| 0:55-1:30 | `run_log.txt`, scroll slowly; then `test_log.txt` | "I ran the full pipeline with one command, `python run_pipeline.py`. It prepares the data, reproduces Milestone 2, tunes XGBoost with 40 settings on time-based cross-validation, compares LightGBM and per-tier models, and only then scores the test days, once. All 11 unit tests pass. The tests check that validation days always come after training days and that clipping is fitted on training rows only." |
| 1:30-2:05 | Notebook: scroll past the tuning chart and the results table | "The notebook walks through every step with the real outputs. The final model is pooled XGBoost. On test it improves MAE over the median baseline, the best constant forecast, by 0.62% on the 70/30 split and 0.94% on 80/20. A bootstrap over whole test days gives a 95% interval above zero on both splits." |
| 2:05-2:30 | Dashboard, **Overview** | "This is the dashboard. Every page fits on one screen, and the split can be switched at the top right. The top row shows the headline numbers, the left chart compares every model with the median baseline, and the table on the right shows how the result was tested. Amber marks intervals that include zero: tuning against the untuned model cannot be told apart, and I show that openly." |
| 2:30-3:05 | **Overview**, point at the middle chart; then switch the split to 80/20 and back | "This is the main finding. The gain at most seconds is a fraction of a percent, but at 15:59:00, whose 60-second window ends at the closing cross, the error falls by about 10% on 70/30 and 18% on 80/20. In the last minute prices converge to the auction price, so the gap between the price and the reference price becomes predictive." |
| 3:05-3:45 | **Replay a day**: stock 45, press **Play day**, then click the 15:59:00 point | "Replay a day shows one test day. Play day runs the auction from 15:50 to 15:59. White is what actually happened, green is the forecast, and crosses mark wrong directions. Clicking any point explains that forecast on the right: SHAP contributions add up exactly to the forecast, green pushes it up and blue pushes it down." |
| 3:45-4:15 | **Where the edge is** | "This page shows what the model relies on, mainly the order book, and when each group of signals matters. Auction prices only appear from 15:55. The stock chart shows the honest caveat: without the 15:59:00 snapshot, the least liquid stock, 143, falls below the baseline." |
| 4:15-4:45 | **Challenge**: choose "Last minute only", play two rounds | "Finally, the challenge. You see the same inputs as the model and call the direction. In last-minute mode the model is right about 69% of the time, so it is hard to beat." |
| 4:45-5:05 | Slide 15 (closing slide) | "To sum up: every choice was made on training days, the test was scored once, the gain is small but real and concentrated in the final minute, and every forecast can be explained. Thank you." |

## Recording

**Screen (no audio).** Use the Windows Snipping Tool (Record) or OBS Studio at 1920x1080, 30 fps, MP4.
Mute the microphone. Follow the left column at a calm pace and pause about two seconds on each page.

**Voice (no video).** Play the screen recording on mute and read the right column as each part comes up.
Use the Voice Recorder app or your phone, in a quiet room, about 20 cm from the microphone.
Save as M4A, MP3 or WAV.

**Then upload both files here.** They will be merged into one MP4: the voice is lined up with the screen,
trimmed at the start and end and normalised in volume, and long gaps are shortened if needed.
