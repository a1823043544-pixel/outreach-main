OUTREACH | AIT201 | Group E
Predicting term deposit subscriptions before a call

Extract the entire ZIP before opening any files. Keep project/ in place.

VIEW RESULTS OFFLINE
Open Results.html in a browser. This snapshot needs no installation.

RUN THE INTERACTIVE DEMO
macOS      Double-click Start Mac.command.
Windows    Double-click Start Windows.bat (64-bit Windows).

Keep your existing Python, including 3.13. Both launchers prepare a separate
Python 3.10 environment for the saved models. If the installer is blocked,
install uv from https://docs.astral.sh/uv/ and reopen the launcher.

The first launch needs internet access to install dependencies. Allow several
minutes. The fitted models are included. Keep the terminal open during the
demo. If no browser tab opens, copy the Dashboard ready URL from the terminal.
Press Ctrl+C in that terminal to stop. If the Mac launcher lacks execute
permission, open Terminal in the extracted folder and run:
    sh "Start Mac.command"

TRY IT
1. Keep Random Forest and the default profile. Move the threshold from 50%
   to 40%. Priority changes while the score stays at 44.5%.
2. Open Campaign results. The lower threshold adds 1,298 records to the
   call list, including 147 more subscribers in the historical test set.
3. Pin the prediction, edit the profile with the pencil and inspect Why this
   score? to see which inputs contributed to the new score.

READ THE EVIDENCE
All paths below are relative to project/.
  data/processed/metadata.json                  split and preprocessing
  outputs/eda/figures/ and outputs/eda/tables/  training-set analysis
  outputs/model_tuning/                         validation results
  outputs/evaluation/model_summary.csv          six classifiers and baseline
  outputs/evaluation/holdout_predictions.csv    individual holdout decisions
  src/ and run_pipeline.py                      model development
  dashboard.py and studio/                      interactive application

All models use the same 36,168 training and 9,043 holdout records (seed 42).
Call duration was excluded. At the saved decision rule Random Forest flags
1,630 records and finds 623 of 1,058 subscribers. Moving the slider does
not change the saved files. Scores are useful for ranking. Do not interpret
them as calibrated subscription probabilities or effects of making a call.

CHECK OR REBUILD (OPTIONAL)
With uv installed, open a terminal in the extracted folder and run:
    cd project
    uv run --python 3.10 --with-requirements requirements.txt python -m unittest discover -s tests

To retrain, use a separate copy. From its project/ directory run:
    uv run --python 3.10 --with-requirements requirements.txt python run_pipeline.py
This replaces processed data, models and results. Results.html remains
a snapshot of the submitted run.

DATA
Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning
Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0)
We split and transformed bank-full.csv for this project.
