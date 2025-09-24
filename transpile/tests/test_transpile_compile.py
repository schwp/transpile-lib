import subprocess
import numpy as np

from transpile.decision_tree import transpile_decision_tree
from transpile.linear_regression import transpile_linear_regression
from transpile.logistic_regression import transpile_logistic_regression

class TestDecisionTree:
    def test_simple_tree(self, good_decision_tree_features, bad_decision_tree_features):
        transpile_decision_tree()
        subprocess.run(['gcc', '-o', 'decision_tree', 'decision_tree.c'], check=True)

        result_good = subprocess.run(['./decision_tree'] + list(map(str, good_decision_tree_features)), capture_output=True, text=True)
        assert result_good.stdout == "1"
        
        result_bad = subprocess.run(['./decision_tree'] + list(map(str, bad_decision_tree_features)), capture_output=True, text=True)
        assert result_bad.stdout == "0"

        subprocess.run(['rm', 'decision_tree', 'decision_tree.c'], check=True)

class TestLinearRegression:
    def test_linear_regression_prediction(self, linear_high_features, linear_low_features):
        transpile_linear_regression("tests/model/linear_regression.joblib")
        subprocess.run(['gcc', '-o', 'linear_model', 'linear_model.c'], check=True)

        result_high = subprocess.run(['./linear_model'] + list(map(str, linear_high_features[0])), capture_output=True, text=True)
        assert result_high.stdout == linear_high_features[1]

        result_low = subprocess.run(['./linear_model'] + list(map(str, linear_low_features[0])), capture_output=True, text=True)
        assert result_low.stdout == linear_low_features[1]

        subprocess.run(['rm', 'linear_model', 'linear_model.c'], check=True)

class TestLogisticRegression:
    def test_logistic_regression(self, logistic_high_features, logistic_low_features):
        transpile_logistic_regression("tests/model/logistic_regression.joblib")
        subprocess.run(['gcc', '-o', 'logistic_model', 'logistic_model.c'], check=True)

        result_high = subprocess.run(['./logistic_model'] + list(map(str, logistic_high_features[0])), capture_output=True, text=True)
        assert np.isclose(float(result_high.stdout), float(logistic_high_features[1]), atol=0.2)

        result_low = subprocess.run(['./logistic_model'] + list(map(str, logistic_low_features[0])), capture_output=True, text=True)
        assert np.isclose(float(result_low.stdout), float(logistic_low_features[1]), atol=0.2)

        subprocess.run(['rm', 'logistic_model', 'logistic_model.c'], check=True)
