import joblib

m = joblib.load(r'e:/ADS/FA2/tuned_random_forest_model.joblib')
fn = getattr(m, 'feature_names_in_', None)
print('n_features_in_', getattr(m, 'n_features_in_', None))
if fn is None:
    print('feature_names_in_ is None')
else:
    print('feature_names_in_ length', len(fn))
    # Print the feature names
    for i, n in enumerate(fn):
        print(i, n)
