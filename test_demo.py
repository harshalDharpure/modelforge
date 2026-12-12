import unittest
from demo import run

class DemoTests(unittest.TestCase):
    def test_scenarios(self):
        self.assertLess(run('trained')['training_mse'], run('baseline')['training_mse'])
        self.assertAlmostEqual(run('trained')['prediction_at_4'], 9, delta=.1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            run("unknown")

if __name__ == "__main__": unittest.main()
