import unittest

import torch

from qwen3_scratch import Qwen3Config, Qwen3ForCausalLM, make_causal_mask, repeat_kv


class Qwen3ScratchTest(unittest.TestCase):
    def test_forward_shape_and_loss(self) -> None:
        config = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=96,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        model = Qwen3ForCausalLM(config)
        input_ids = torch.randint(0, config.vocab_size, (3, 7))

        output = model(input_ids, labels=input_ids)

        self.assertEqual(output["logits"].shape, (3, 7, config.vocab_size))
        self.assertEqual(output["loss"].ndim, 0)

    def test_repeat_kv_expands_grouped_heads(self) -> None:
        kv = torch.randn(2, 2, 5, 8)
        repeated = repeat_kv(kv, num_repeats=3)

        self.assertEqual(repeated.shape, (2, 6, 5, 8))
        self.assertTrue(torch.equal(repeated[:, 0], kv[:, 0]))
        self.assertTrue(torch.equal(repeated[:, 1], kv[:, 0]))
        self.assertTrue(torch.equal(repeated[:, 2], kv[:, 0]))
        self.assertTrue(torch.equal(repeated[:, 3], kv[:, 1]))

    def test_causal_mask_blocks_future_tokens(self) -> None:
        input_ids = torch.ones(1, 4, dtype=torch.long)
        mask = make_causal_mask(input_ids)

        self.assertEqual(mask.shape, (1, 1, 4, 4))
        self.assertEqual(mask[0, 0, 0, 0].item(), 0.0)
        self.assertLess(mask[0, 0, 0, 1].item(), -1e20)
        self.assertEqual(mask[0, 0, 3, 0].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
