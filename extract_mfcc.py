

import os
import librosa
import numpy as np
from tqdm import tqdm


RAW_AUDIO_PATH = 'data/audio/raw/UrbanSound8K/UrbanSound8K/audio/'
SAVE_PATH = 'data/audio/processed/mfcc/'

os.makedirs(SAVE_PATH, exist_ok=True)


for fold in sorted(os.listdir(RAW_AUDIO_PATH)):
    fold_path = os.path.join(RAW_AUDIO_PATH, fold)
    if not os.path.isdir(fold_path):
        continue

    print(f"[INFO] Processing Fold: {fold}")
    
    for filename in tqdm(os.listdir(fold_path)):
        if not filename.endswith(".wav"):
            continue

        file_path = os.path.join(fold_path, filename)
        try:
            
            y, sr = librosa.load(file_path, sr=None)

          
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc = mfcc.T  

            
            save_file = os.path.join(SAVE_PATH, filename.replace(".wav", ".npy"))
            np.save(save_file, mfcc)
        except Exception as e:
            print(f"[ERROR] Failed for {filename}: {e}")
