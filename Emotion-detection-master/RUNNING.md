Quick run instructions

1) Activate the project's virtual environment (PowerShell):

   cd C:\Users\User\Desktop\Emotion-detection-master
   .\venv\Scripts\Activate.ps1

2) Train (example, set epochs first if you want):

   cd src
   $Env:EPOCHS=3   # optional
   python emotions.py --mode train

3) Run webcam display (uses `model.weights.h5` in `src`):

   cd src
   python emotions.py --mode display

Alternatively use the helper scripts in the repo root:

   .\run_train.ps1
   .\run_display.ps1
