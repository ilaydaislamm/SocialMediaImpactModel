ModelFile.py handles:

Reading dataset
Preprocessing and encoding
Training the neural network
Saving:
encoders.pkl
SocialMediaAffectClassifier.pth
Inference in app.py loads those artifacts to ensure train/inference preprocessing consistency.

Important:

Input categories must match training-time encoder expectations.
Unknown or incompatible categories can produce encoding errors.
This project is for educational/demo purposes.
