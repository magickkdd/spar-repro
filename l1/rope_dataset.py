#!/usr/bin/env python3
import json

import torch

from spar.training.sft_dataset import EpisodeSFTDataset
from spar.training.sft_tokens import episode_tokens


class RopeEpisodeSFTDataset(EpisodeSFTDataset):
    def __init__(self, *args, rope_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rope_model = rope_model

    def item(self, index: int) -> dict:
        line, root = self.records[index]
        tokens = episode_tokens(
            self.processor,
            json.loads(line),
            root,
            visual_aug_prob=self.visual_aug_prob,
            visual_aug_geometric=self.visual_aug_geometric,
            **self.template_kwargs,
        )
        input_ids = torch.tensor(tokens["input_ids"], dtype=torch.long)
        loss_mask = torch.tensor(tokens["loss_mask"], dtype=torch.long)
        vision: dict[str, list[torch.Tensor]] = {}
        for segment in tokens["vision"]:
            for key, value in segment.items():
                if key != "mm_token_type_ids":
                    vision.setdefault(key, []).append(value)
        multi_modal_inputs = {key: torch.cat(values, dim=0) for key, values in vision.items()}
        if "pixel_values" in multi_modal_inputs:
            multi_modal_inputs["pixel_values"] = multi_modal_inputs["pixel_values"].to(self.pixel_dtype)

        mm_token_type_ids = (
            input_ids == self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        ).long()
        vision_positions, _ = self.rope_model.get_rope_index(
            input_ids=input_ids.unsqueeze(0),
            attention_mask=torch.ones_like(input_ids).unsqueeze(0),
            mm_token_type_ids=mm_token_type_ids.unsqueeze(0),
            image_grid_thw=multi_modal_inputs.get("image_grid_thw"),
        )
        text_positions = torch.arange(input_ids.shape[0], dtype=torch.long).unsqueeze(0)
        position_ids = torch.cat((text_positions, vision_positions[:, 0].long()), dim=0)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
            "multi_modal_inputs": multi_modal_inputs,
        }
