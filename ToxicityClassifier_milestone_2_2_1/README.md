## Creating a python virtual environment and installing dependencies
Create a python virtual environment and install all the requirements:
```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Code structure and outputs
This folder contains four python scripts- one for the bindcraft round 1 prediction, bakeoff binders prediction, and two analysis files that compare the distribution of toxic:nontoxic proteins between the experimental data and predicted datasets.

Embeddings are all saved in the embeddings folder, while all predictions of toxicity are in the predictions folder.

The predictions folder contains subfolders that each have copies of bakeoff binders along with predicted toxicity values, and a concatenated csv file. 

The model has not been changed from Milestone 2.1.2 other than the addition of probabilities given with predictions. This does slightly change the performance metrics (Platt scaling slightly changes the decision boundary of the SVM itself) but is minimal and the test set matrix is still consistent. 

To run code, run 
```sh
python ToxClassifier_BC_Round1_Prediction.py
python ToxClassifier_Bakeoff_Prediction.py
python Bakeoff_Predictions_ToxPrevalence.py
python BC_R1_tox_distribution.py
```