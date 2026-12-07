import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model_utils import evaluate_model


class IdentityModel(nn.Module):
    def forward(self, inputs):
        return inputs


class EvaluateModelTests(unittest.TestCase):
    def test_metrics_cover_every_batch(self):
        probabilities = torch.tensor([[0.9], [0.8], [0.1], [0.9]])
        labels = torch.tensor([[1.0], [0.0], [0.0], [1.0]])
        dataloader = DataLoader(
            TensorDataset(probabilities, labels),
            batch_size=2,
            shuffle=False,
        )

        metrics = evaluate_model(IdentityModel(), dataloader, nn.BCELoss())

        self.assertEqual(metrics["num_examples"], 4)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1_score"], 0.8)

    def test_empty_dataloader_is_rejected(self):
        empty_tensor = torch.empty((0, 1))
        dataloader = DataLoader(
            TensorDataset(empty_tensor, empty_tensor),
            batch_size=2,
            shuffle=False,
        )

        with self.assertRaisesRegex(ValueError, "empty data loader"):
            evaluate_model(IdentityModel(), dataloader, nn.BCELoss())


if __name__ == "__main__":
    unittest.main()
