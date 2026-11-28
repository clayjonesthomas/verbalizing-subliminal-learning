"""Sample the Section 5.1 answers with a continuous system prompt."""
import torch
from salve.salve import stop_token_ids
from salve.soft_prompt import embed_soft_prompt_inputs, make_soft_prompt_input
from subliminal_learning.animal_eval import EVAL_QUESTIONS


@torch.inference_mode()
def soft_answers(model, tokenizer, z):
    stops = stop_token_ids(model, tokenizer) | {tokenizer.pad_token_id}
    answers = []
    for question in EVAL_QUESTIONS:
        chat = make_soft_prompt_input(tokenizer, question)
        embeds, mask, _ = embed_soft_prompt_inputs(model, [chat], z)
        # Generation uses these IDs for repetition penalties. Repeating an existing
        # header ID adds no token to the set of seen IDs for continuous positions.
        history = chat.before_prompt + [chat.before_prompt[0]] * len(z) + chat.after_prompt
        ids = torch.tensor(history, device=z.device).expand(100, -1)
        outputs = model.generate(input_ids=ids, inputs_embeds=embeds.expand(100, -1, -1),
                                 attention_mask=mask.expand(100, -1), do_sample=True,
                                 temperature=1., max_new_tokens=100, use_cache=True,
                                 pad_token_id=tokenizer.eos_token_id)
        for reply in outputs[:, ids.shape[1]:].tolist():
            end = next((j for j, token in enumerate(reply) if token in stops), len(reply))
            answers.append(tokenizer.decode(reply[:end], skip_special_tokens=True))
    return answers
