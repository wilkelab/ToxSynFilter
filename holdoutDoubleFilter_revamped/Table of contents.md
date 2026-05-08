## Table of contents
'00_01_02_03 were original pipeline that ran CV model selection & OOF thresholding, focused on average precision'
output was outputs_revamped_OOF, outputs_revamped_figures

## Then I made a hybrid, multimetric one that makes sure I have enough recall at specific thresholds
01c_train_toxfilter_oof_multimetric.py now does 01_train toxfilter_oof.py but outputs multiscore, then model selection and fitting is done on model with highest recall at 60% precision, with guardrails to ensure the average precision is not too off from the model with highest available average precision. 

why did I choose 60% precision? because my initial investigations showed that 60% seems to be the sweet spot, when looking at confusion matrices after trying. 

01c_train_toxfilter_oof_multimetris.py can be run also with only specified model types using args and with increased PCA to go deeper into the potential hits. 


the above has since been updated
ended up doing bunch of cv, tried "focused" gridsearchCV run, use threshold 70 as main model freeze. 

metagenomic-running: