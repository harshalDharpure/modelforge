import unittest
from demo import run
from training.linear import train
from training.metrics import mean_squared_error

class DemoTests(unittest.TestCase):
    def test_scenarios(self):
        self.assertLess(run('trained')['training_mse'], run('baseline')['training_mse'])
        self.assertAlmostEqual(run('trained')['prediction_at_4'], 9, delta=.1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            run("unknown")

    def test_training_reduces_error_on_another_dataset(self):
        points = [(0., 2.), (1., 5.), (2., 8.)]
        weight, bias = train(points)
        self.assertLess(mean_squared_error(points, weight, bias), 0.001)

    def test_empty_data_and_bad_settings_are_rejected(self):
        with self.assertRaises(ValueError): train([])
        with self.assertRaises(ValueError): mean_squared_error([], 0, 0)
        with self.assertRaises(ValueError): train([(1, 2)], steps=-1)

if __name__ == "__main__": unittest.main()
