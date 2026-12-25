"""Offline regression tests for planning tokens on padded and aligned vocabularies."""
import unittest
from unittest.mock import MagicMock, patch

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from model.load_model import MyAutoModelForCausalLM, planning_token_ids


class PlanningTokenTest(unittest.TestCase):
    def load(self, rows, mode, initialize=True):
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=rows, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2,
        ))
        inputs = model.get_input_embeddings().weight.detach().clone()
        outputs = model.get_output_embeddings().weight.detach().clone()
        with patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model):
            model = MyAutoModelForCausalLM.from_pretrained(
                n_tokens=2, prompt_tokens=[10, 11], parameter_efficient_mode=mode,
                initialize_tokens=[3, 4] if initialize else None,
            )
        return model, inputs, outputs

    def test_full_finetuning_initializes_the_actual_ids(self):
        for rows in (10, 16):
            with self.subTest(rows=rows):
                model, inputs, outputs = self.load(rows, "none")
                for layer, original in ((model.get_input_embeddings(), inputs),
                                        (model.get_output_embeddings(), outputs)):
                    torch.testing.assert_close(layer.weight[:10], original[:10])
                    torch.testing.assert_close(layer.weight[10:], original[[3, 4]])

    def test_prompt_layers_receive_gradients(self):
        for rows in (10, 16):
            with self.subTest(rows=rows):
                model, inputs, outputs = self.load(rows, "lora+prompt-tuning")
                x = model.get_input_embeddings().new_embedding.weight
                y = model.get_output_embeddings().new_linear.weight
                torch.testing.assert_close(x, inputs[[3, 4]])
                torch.testing.assert_close(y, outputs[[3, 4]])
                ids = torch.tensor([[2, 10, 11, 5]])
                result = model(ids, labels=ids)
                self.assertEqual(result.logits.size(-1), 12)
                result.loss.backward()
                for weight in (x, y):
                    self.assertTrue((weight.grad.norm(dim=1) > 0).all())

    def test_full_checkpoint_is_not_resized_on_evaluation(self):
        model, inputs, outputs = self.load(12, "none", initialize=False)
        torch.testing.assert_close(model.get_input_embeddings().weight, inputs)
        torch.testing.assert_close(model.get_output_embeddings().weight, outputs)

    def test_rejects_ids_outside_the_tokenizer_suffix(self):
        tokenizer = MagicMock()
        tokenizer.__len__.return_value = 12
        tokenizer.convert_tokens_to_ids.return_value = [3, 4]
        with self.assertRaises(ValueError):
            planning_token_ids(tokenizer, ["<prefix_0>", "<prefix_1>"])
