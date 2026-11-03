# Input resolution comparison

EfficientNet-B0 / Freeze / Bilinear / unweighted CE / no augmentation.

## Per-seed results

image_size,seed,best_epoch,validation_macro_f1,peak_allocated_mib,peak_reserved_mib,training_loop_seconds,test_macro_f1
224,42,10,0.9382052415960522,446.68115234375,674.0,234.6501128,0.8920345455414063
224,43,5,0.9375037394998325,447.08740234375,606.0,205.13094880000062,0.9013996020460601
224,44,7,0.9415821224706618,447.08740234375,606.0,217.17317170000024,0.9075580078734575
320,42,6,0.9504251211416673,807.25927734375,1378.0,372.2888320000002,0.9203998191223965
320,43,6,0.9511596956925531,807.25927734375,1378.0,340.7146087000001,0.9084123875834058
320,44,7,0.9543539078462225,807.25927734375,1378.0,340.15319329999966,0.9160764640856376


## Validation summary

,validation_macro_f1,validation_macro_f1,training_loop_seconds,training_loop_seconds,peak_allocated_mib,peak_allocated_mib
,mean,std,mean,std,mean,std
image_size,,,,,,
224,0.9390970345221822,0.002180544170960325,218.98474443333362,14.842729117006492,446.9519856770833,0.23454854685828957
320,0.951979574893481,0.002088777793485494,351.05221133333333,18.39359507594332,807.25927734375,0.0


## Paired validation differences

seed,224,320,delta_320_minus_224
42,0.9382052415960522,0.9504251211416673,0.012219879545615098
43,0.9375037394998325,0.9511596956925531,0.013655956192720642
44,0.9415821224706618,0.9543539078462225,0.012771785375560785


Only validation metrics guide resolution selection. Test metrics are descriptive; this test set has been examined previously.

Three seeds on one fixed group split measure training variability, not variability across data splits. No claim of statistical superiority is made.

Both sizes were generated independently from original crops with the same preprocessing function. Regenerated 224 images differ from historical inputs; source_manifest.csv records per-image pixel differences. Historical scores are context only; the fresh 224 runs are the experimental control.

Training-loop timing includes data loading, training, validation and best-state copies; preprocessing and deferred test evaluation are excluded.