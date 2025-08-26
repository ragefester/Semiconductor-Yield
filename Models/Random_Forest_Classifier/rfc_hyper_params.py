from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()

from pprint import pprint
print('Parameters currently in use:\n')
pprint(model.get_params())
