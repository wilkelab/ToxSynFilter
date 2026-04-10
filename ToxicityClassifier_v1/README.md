## Creating a python virtual environment and installing dependencies
Create a python virtual environment and install all the requirements:
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Code structure and outputs
My code saves any important outputs in the outputs directory. The main one is the confusion matrix, but also performance metrics are saved as a csv. Model embedding-converted tox dataset is also saved as a csv (embeddings.csv) and will be used to save time for reruns if it's available. The embeddings.csv file isn't included so that the first run can verify reproducible embedding extraction.

To run code, simply run 
```sh
python ToxClassifier012826.py
```
and it should be running.