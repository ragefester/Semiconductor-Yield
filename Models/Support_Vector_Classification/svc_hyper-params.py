from sklearn.svm import SVC
model = SVC()

from pprint import pprint
print('Parameters currently in use:\n')
pprint(model.get_params())